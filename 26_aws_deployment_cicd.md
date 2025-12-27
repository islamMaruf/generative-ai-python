# Chapter 26: AWS Deployment with CI/CD - Production-Ready GenAI Applications

## Concept Overview: From Local Development to Cloud Production

### The Deployment Challenge in GenAI Applications

You've built powerful chatbots locally—medical advisors, GitHub repository analyzers, Zomato food ordering systems. Your applications work flawlessly on localhost:8080, but how do you share them with the world? Chapter 25 introduced Chainlit for professional UIs; this chapter tackles the final frontier: **production deployment on AWS with zero-downtime CI/CD**.

**The Manual Deployment Problem:**
- **Scenario**: You deploy your medical chatbot to AWS manually
- **Process**: Stop server → Upload new code → Install dependencies → Restart server
- **Downtime**: 3+ hours where your application shows "503 Service Unavailable"
- **User impact**: Users abandon your app, move to competitors (ChatGPT never goes down)
- **Business cost**: Lost revenue, damaged reputation, support tickets surge

**Real-World Example:**
Imagine ChatGPT went offline for 3 hours every time OpenAI pushed an update. Users would immediately switch to Google Bard, Claude, or other alternatives. Your GenAI application faces the same expectations—**users demand 24/7 availability**.

**CI/CD Solution:**
- **Continuous Integration**: Automated testing and Docker image building
- **Continuous Deployment**: Automated deployment to AWS without stopping the server
- **Zero downtime**: Old version runs while new version deploys, seamless transition
- **Developer workflow**: `git push origin main` → Automatic deployment (no manual steps)

### AWS Deployment Architecture

**Components:**
1. **Docker**: Containerizes your Python application (eliminates "works on my machine" issues)
2. **ECR** (Elastic Container Registry): Private Docker image storage (like Docker Hub but AWS-hosted)
3. **EC2** (Elastic Compute Cloud): Virtual server running your containerized application
4. **GitHub Actions**: CI/CD automation (triggers on git push)
5. **IAM** (Identity and Access Management): Security credentials for AWS access

**Workflow:**
```
Developer → git push → GitHub Actions → Build Docker Image → Push to ECR → Pull to EC2 → Run Container → Users Access via Public IP
```

**Key Benefits:**
- **Automation**: Deploy 10x faster (3 hours → 15 minutes)
- **Consistency**: Same environment dev/staging/prod (Docker guarantees this)
- **Scalability**: Easy to add more EC2 instances behind load balancer
- **Security**: Secrets managed via GitHub Secrets, never committed to repo
- **Monitoring**: EC2 CloudWatch tracks CPU, memory, errors automatically

### Why This Matters for GenAI Applications

**GenAI-Specific Challenges:**
1. **Large models**: Llama 2 7B requires 14GB disk space, 8GB RAM minimum
2. **Dependency hell**: PyTorch, CUDA, transformers, sentence-transformers version conflicts
3. **API keys**: OpenAI, Pinecone, AWS credentials must stay secret
4. **Vector databases**: Pinecone/ChromaDB data must persist across deployments
5. **Long inference times**: 5-10 second LLM responses require async handling

**Docker Solves:**
- Pre-installs all dependencies in image (PyTorch 2.0, Python 3.10, CUDA 11.8)
- Isolates application from host OS (no conflicts with other projects)
- Versioned deployments (rollback to previous Docker image if new version fails)

**ECR + EC2 Combination:**
- ECR stores large Docker images (5-10GB for GenAI apps with models)
- EC2 provides GPU instances (ml.g5.xlarge for real-time LLM inference)
- Elastic IPs enable static endpoint (users bookmark your chatbot URL)

## Core Theory: CI/CD Pipeline Architecture

### GitHub Actions Workflow File Structure

**YAML Configuration (.github/workflows/main.yml):**
```yaml
name: CI/CD Deployment Pipeline

on:
  push:
    branches:
      - main  # Triggers on push to main branch

jobs:
  integration:
    name: Continuous Integration
    runs-on: self-hosted  # Runs on your EC2 instance
    
    steps:
      - name: Checkout Code
        uses: actions/checkout@v3
      
      - name: Configure AWS Credentials
        uses: aws-actions/configure-aws-credentials@v1
        with:
          aws-access-key-id: ${{ secrets.AWS_ACCESS_KEY_ID }}
          aws-secret-access-key: ${{ secrets.AWS_SECRET_ACCESS_KEY }}
          aws-region: ap-south-1
      
      - name: Login to Amazon ECR
        id: login-ecr
        uses: aws-actions/amazon-ecr-login@v1
      
      - name: Build Docker Image
        env:
          ECR_REGISTRY: ${{ steps.login-ecr.outputs.registry }}
          ECR_REPOSITORY: ${{ secrets.ECR_REPO }}
          IMAGE_TAG: latest
        run: |
          docker build -t $ECR_REGISTRY/$ECR_REPOSITORY:$IMAGE_TAG .
      
      - name: Push Docker Image to ECR
        env:
          ECR_REGISTRY: ${{ steps.login-ecr.outputs.registry }}
          ECR_REPOSITORY: ${{ secrets.ECR_REPO }}
          IMAGE_TAG: latest
        run: |
          docker push $ECR_REGISTRY/$ECR_REPOSITORY:$IMAGE_TAG

  deployment:
    name: Continuous Deployment
    needs: integration  # Runs after integration job completes
    runs-on: self-hosted
    
    steps:
      - name: Configure AWS Credentials
        uses: aws-actions/configure-aws-credentials@v1
        with:
          aws-access-key-id: ${{ secrets.AWS_ACCESS_KEY_ID }}
          aws-secret-access-key: ${{ secrets.AWS_SECRET_ACCESS_KEY }}
          aws-region: ap-south-1
      
      - name: Login to Amazon ECR
        id: login-ecr
        uses: aws-actions/amazon-ecr-login@v1
      
      - name: Pull Docker Image from ECR
        env:
          ECR_REGISTRY: ${{ steps.login-ecr.outputs.registry }}
          ECR_REPOSITORY: ${{ secrets.ECR_REPO }}
          IMAGE_TAG: latest
        run: |
          docker pull $ECR_REGISTRY/$ECR_REPOSITORY:$IMAGE_TAG
      
      - name: Stop Old Container
        run: |
          docker stop medical-chatbot || true
          docker rm medical-chatbot || true
      
      - name: Run New Container
        env:
          ECR_REGISTRY: ${{ steps.login-ecr.outputs.registry }}
          ECR_REPOSITORY: ${{ secrets.ECR_REPO }}
          IMAGE_TAG: latest
          PINECONE_API_KEY: ${{ secrets.PINECONE_API_KEY }}
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
        run: |
          docker run -d \
            --name medical-chatbot \
            -p 8080:8080 \
            -e PINECONE_API_KEY=$PINECONE_API_KEY \
            -e OPENAI_API_KEY=$OPENAI_API_KEY \
            $ECR_REGISTRY/$ECR_REPOSITORY:$IMAGE_TAG
```

**How It Works:**
1. **Trigger**: Developer pushes code to `main` branch on GitHub
2. **Checkout**: GitHub Actions clones repository to self-hosted runner (EC2)
3. **Authenticate**: Logs into AWS using IAM credentials from GitHub Secrets
4. **Build**: Executes `docker build` to create Docker image from Dockerfile
5. **Push to ECR**: Uploads image to Elastic Container Registry (private storage)
6. **Pull from ECR**: Downloads latest image to EC2 instance
7. **Container Management**: Stops old container, starts new container with updated code
8. **Environment Variables**: Injects API keys securely (not hardcoded in image)

### Dockerfile for GenAI Applications

**Production-Ready Dockerfile:**
```dockerfile
# Base image: Python 3.10 slim (reduces image size 3GB → 1.5GB)
FROM python:3.10-slim-buster

# Set working directory inside container
WORKDIR /app

# Copy requirements first (Docker layer caching optimization)
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source code
COPY . .

# Expose port 8080 (Flask app listens here)
EXPOSE 8080

# Command to run application
CMD ["python3", "app.py"]
```

**Optimization Strategies:**

**1. Multi-Stage Builds (for smaller images):**
```dockerfile
# Stage 1: Build dependencies
FROM python:3.10 AS builder
WORKDIR /app
COPY requirements.txt .
RUN pip install --user --no-cache-dir -r requirements.txt

# Stage 2: Runtime (copies only necessary files)
FROM python:3.10-slim-buster
WORKDIR /app
COPY --from=builder /root/.local /root/.local
COPY . .
ENV PATH=/root/.local/bin:$PATH
CMD ["python3", "app.py"]
```

**Why This Matters:**
- **Stage 1**: Installs 2GB of build tools (gcc, make, headers) needed for compiling packages
- **Stage 2**: Copies only compiled packages (500MB), discards build tools
- **Result**: Final image 1.2GB vs 3.5GB (65% smaller, faster pulls from ECR)

**2. Layer Caching Strategy:**
```dockerfile
# ❌ Bad: Invalidates cache on every code change
COPY . .
RUN pip install -r requirements.txt

# ✅ Good: Requirements cached unless requirements.txt changes
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
```

**Impact:**
- **First build**: 15 minutes (downloads PyTorch, transformers, etc.)
- **Subsequent builds** (code changes): 30 seconds (reuses cached pip installs)
- **Savings**: 97% faster builds after first deployment

### .dockerignore Best Practices

**Exclude Unnecessary Files:**
```
# Python artifacts
__pycache__/
*.pyc
*.pyo
*.pyd
.Python
env/
venv/
.venv/

# Git metadata
.git/
.gitignore
.gitattributes

# IDE settings
.vscode/
.idea/
*.swp

# Large model files (download in runtime, not bake into image)
models/
*.bin
*.pt
*.safetensors

# Environment variables (inject via docker run -e)
.env
.env.local

# Development databases (use Pinecone in prod, not local ChromaDB)
db/
chroma_db/

# Documentation
README.md
docs/
```

**Why Exclude Models:**
- **Problem**: Llama 2 7B model = 13GB, Docker image becomes 14GB total
- **Solution**: Download model on first EC2 startup via script
- **Benefit**: Image size 1.5GB vs 14GB (9x smaller, 9x faster ECR push/pull)

**Runtime Model Download (in app.py):**
```python
import os
from transformers import AutoModel

MODEL_DIR = "/opt/models"

def download_model_if_missing():
    """Download model to persistent directory on first run."""
    model_path = os.path.join(MODEL_DIR, "llama-2-7b")
    
    if not os.path.exists(model_path):
        print("📥 Downloading Llama 2 7B model (one-time, ~10 min)...")
        model = AutoModel.from_pretrained(
            "meta-llama/Llama-2-7b-hf",
            cache_dir=MODEL_DIR
        )
        print("✅ Model downloaded successfully")
    else:
        print("✅ Model already cached")

# Call on application startup
download_model_if_missing()
```

### IAM User and Policies Configuration

**Required Policies:**
1. **AmazonEC2ContainerRegistryFullAccess**: Push/pull Docker images to/from ECR
2. **AmazonEC2FullAccess**: Manage EC2 instances (start, stop, configure)

**Why Full Access:**
- **ECR**: GitHub Actions needs to create repositories, push images, set permissions
- **EC2**: Self-hosted runner needs to manage its own instance lifecycle

**Security Best Practices:**
```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "ecr:GetAuthorizationToken",
        "ecr:BatchCheckLayerAvailability",
        "ecr:GetDownloadUrlForLayer",
        "ecr:PutImage",
        "ecr:InitiateLayerUpload",
        "ecr:UploadLayerPart",
        "ecr:CompleteLayerUpload"
      ],
      "Resource": "*"
    },
    {
      "Effect": "Allow",
      "Action": [
        "ec2:DescribeInstances",
        "ec2:StartInstances",
        "ec2:StopInstances"
      ],
      "Resource": "arn:aws:ec2:ap-south-1:123456789012:instance/i-0abc123def456"
    }
  ]
}
```

**Least Privilege Principle:**
- Start with full access for setup
- After deployment works, restrict to specific actions
- Use resource ARNs (not `*`) to limit scope

### GitHub Secrets Management

**Required Secrets:**
- `AWS_ACCESS_KEY_ID`: IAM user access key (from CSV download)
- `AWS_SECRET_ACCESS_KEY`: IAM user secret key (from CSV download)
- `AWS_DEFAULT_REGION`: e.g., `ap-south-1` (Mumbai), `us-east-1` (N. Virginia)
- `ECR_REPO`: Repository name, e.g., `medical-chatbot`
- `PINECONE_API_KEY`: Vector database authentication
- `OPENAI_API_KEY`: LLM access

**Setup Process:**
1. **Navigate**: GitHub repo → Settings → Secrets and variables → Actions
2. **Create**: Click "New repository secret"
3. **Name**: Exact match (case-sensitive, underscores matter)
4. **Value**: Paste from CSV (no quotes, no whitespace)
5. **Verify**: Secrets show as `***` (never displayed again)

**Security Implications:**
- **Encrypted at rest**: GitHub encrypts secrets using AES-256
- **Encrypted in transit**: HTTPS for all secret access
- **Audit logs**: Track who accessed secrets when
- **Rotation**: Change keys every 90 days (compliance requirement)

**Access in Workflow:**
```yaml
env:
  OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
```

**Never Do This:**
```python
# ❌ NEVER commit API keys in code
OPENAI_API_KEY = "sk-proj-abc123def456..."

# ✅ Always use environment variables
import os
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
```

## Practical Examples: Step-by-Step AWS Deployment

### Example 1: Creating IAM User with Policies

**Step 1: Navigate to IAM Service**
```
AWS Console → Search "IAM" → Users → Create user
```

**Step 2: User Configuration**
- **User name**: `medical-chatbot-deployer`
- **Access type**: Programmatic access (generates access keys)
- **Console access**: Not needed (purely for CI/CD automation)

**Step 3: Attach Policies**
```
Filter: "ECR" → Select "AmazonEC2ContainerRegistryFullAccess"
Filter: "EC2" → Select "AmazonEC2FullAccess"
```

**Step 4: Create User and Download Credentials**
```csv
User name,Access key ID,Secret access key
medical-chatbot-deployer,AKIAIOSFODNN7EXAMPLE,wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY
```

**Security Warning:**
- Download CSV immediately (secret key shown only once)
- Store in password manager (1Password, LastPass, Bitwarden)
- Never commit to git, email, or Slack
- Delete CSV after storing in GitHub Secrets

**Cost Tracking:**
IAM users are free, but actions performed cost money:
- ECR storage: $0.10/GB/month
- EC2 t2.large: $0.0928/hour ($67/month)
- Data transfer: $0.09/GB outbound

### Example 2: Creating ECR Repository

**Step 1: Navigate to ECR**
```
AWS Console → Search "ECR" → Elastic Container Registry → Create repository
```

**Step 2: Repository Configuration**
- **Visibility**: Private (public exposes your code)
- **Repository name**: `medical-chatbot` (lowercase, hyphens allowed)
- **Tag immutability**: Disabled (allows overwriting `latest` tag)
- **Scan on push**: Enabled (detects vulnerabilities)
- **Encryption**: AES-256 (default, free)

**Step 3: Copy Repository URI**
```
123456789012.dkr.ecr.ap-south-1.amazonaws.com/medical-chatbot
```

**Parse Components:**
- `123456789012`: AWS account ID
- `dkr.ecr`: Docker registry prefix
- `ap-south-1`: Region (Mumbai)
- `amazonaws.com`: Domain
- `medical-chatbot`: Repository name

**Usage in GitHub Secrets:**
```
ECR_REPO = "medical-chatbot"
# Full URI reconstructed in workflow: ${{ steps.login-ecr.outputs.registry }}/medical-chatbot
```

**Repository Policies (Advanced):**
```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "AllowPushPull",
      "Effect": "Allow",
      "Principal": {
        "AWS": "arn:aws:iam::123456789012:user/medical-chatbot-deployer"
      },
      "Action": [
        "ecr:GetDownloadUrlForLayer",
        "ecr:BatchGetImage",
        "ecr:BatchCheckLayerAvailability",
        "ecr:PutImage",
        "ecr:InitiateLayerUpload",
        "ecr:UploadLayerPart",
        "ecr:CompleteLayerUpload"
      ]
    }
  ]
}
```

### Example 3: Launching and Configuring EC2 Instance

**Step 1: Launch Instance**
```
AWS Console → EC2 → Instances → Launch instance
```

**Configuration:**
- **Name**: `medical-chatbot-server`
- **AMI**: Ubuntu Server 22.04 LTS (free tier eligible)
- **Instance type**: `t2.large` (8GB RAM, 2 vCPU)
  - **Why 8GB**: Flask app (500MB) + Pinecone client (200MB) + OpenAI SDK (100MB) + OS (1GB) + buffer (6.2GB)
  - **Why not t2.micro**: Only 1GB RAM, app crashes on startup
- **Key pair**: Create new → `medical-chatbot-key.pem` (download immediately)
- **Network settings**:
  - Allow HTTPS (443)
  - Allow HTTP (80)
  - Allow SSH (22) from "My IP" only (security)
- **Storage**: 30 GB gp3 SSD
  - **Breakdown**: OS (8GB) + Docker images (10GB) + logs (5GB) + buffer (7GB)

**Cost Analysis:**
```
t2.large: $0.0928/hour
Monthly: $0.0928 × 24 × 30 = $66.82
Yearly: $66.82 × 12 = $801.84
```

**Alternative: GPU Instance (for LLM inference):**
```
Instance Type: ml.g5.xlarge
vCPUs: 4
RAM: 16 GB
GPU: 1 × NVIDIA A10G (24GB VRAM)
Cost: $1.006/hour ($730/month)

Use case: Real-time Llama 2 7B inference
Response time: 0.8s vs 5s on CPU
```

**Step 2: Connect to Instance**
```
Select instance → Connect → EC2 Instance Connect → Connect
```

**Alternative (SSH from local terminal):**
```bash
chmod 400 medical-chatbot-key.pem
ssh -i medical-chatbot-key.pem ubuntu@ec2-13-126-45-67.ap-south-1.compute.amazonaws.com
```

**Step 3: Update System Packages**
```bash
# Update package index
sudo apt update

# Upgrade installed packages
sudo apt upgrade -y
```

**Output:**
```
Hit:1 http://ap-south-1.ec2.archive.ubuntu.com/ubuntu jammy InRelease
Get:2 http://ap-south-1.ec2.archive.ubuntu.com/ubuntu jammy-updates InRelease [119 kB]
...
Reading package lists... Done
Building dependency tree... Done
Reading state information... Done
Calculating upgrade... Done
The following packages will be upgraded:
  libssl3 openssl python3.10
3 upgraded, 0 newly installed, 0 to remove and 0 not upgraded.
```

### Example 4: Installing Docker on EC2

**Step 1: Install Docker Dependencies**
```bash
sudo apt-get install -y \
    ca-certificates \
    curl \
    gnupg \
    lsb-release
```

**Step 2: Add Docker GPG Key**
```bash
sudo mkdir -p /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
```

**Step 3: Add Docker Repository**
```bash
echo \
  "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu \
  $(lsb_release -cs) stable" | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
```

**Step 4: Install Docker Engine**
```bash
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
```

**Step 5: Add User to Docker Group (Avoid sudo)**
```bash
sudo usermod -aG docker $USER
newgrp docker
```

**Step 6: Verify Installation**
```bash
docker --version
```

**Expected Output:**
```
Docker version 24.0.7, build afdd53b
```

**Test Docker:**
```bash
docker run hello-world
```

**Output:**
```
Unable to find image 'hello-world:latest' locally
latest: Pulling from library/hello-world
719385e32844: Pull complete
Digest: sha256:4f53e2564790c8e7856ec08e384732aa38dc43c52f02952483e3f003afbf23db
Status: Downloaded newer image for hello-world:latest

Hello from Docker!
This message shows that your installation appears to be working correctly.
```

**Why Docker Group Matters:**
- **Without group**: Must prefix every command with `sudo docker ...`
- **With group**: Run `docker ...` directly (GitHub Actions runner needs this)
- **Security trade-off**: Docker group = root-equivalent access (acceptable for CI/CD dedicated instances)

### Example 5: Setting Up Self-Hosted GitHub Runner

**Why Self-Hosted Runner:**
- **GitHub-hosted runners**: Ephemeral VMs, no persistent state, 2-core CPU only
- **Self-hosted runner**: Your EC2 instance, persistent Docker cache, GPU support if needed

**Step 1: Navigate to Repository Settings**
```
GitHub repo → Settings → Actions → Runners → New self-hosted runner
```

**Step 2: Select Linux as Platform**

**Step 3: Execute Commands on EC2**

**Download Runner:**
```bash
mkdir actions-runner && cd actions-runner
curl -o actions-runner-linux-x64-2.311.0.tar.gz -L https://github.com/actions/runner/releases/download/v2.311.0/actions-runner-linux-x64-2.311.0.tar.gz
tar xzf actions-runner-linux-x64-2.311.0.tar.gz
```

**Configure Runner:**
```bash
./config.sh --url https://github.com/yourusername/medical-chatbot --token ABCDEFGHIJK1234567890
```

**Configuration Prompts:**
```
Enter the name of the runner group [Default: press Enter]
> [ENTER]

Enter the name of runner [Default: ip-172-31-18-45]: 
> self-hosted

Enter any additional labels [Default: press Enter]:
> [ENTER]

Enter name of work folder [Default: _work]:
> [ENTER]
```

**Why "self-hosted" Name Matters:**
- GitHub Actions workflow specifies `runs-on: self-hosted`
- Runner name must match exactly (case-sensitive)
- Multiple runners can share same label for load balancing

**Step 4: Start Runner**
```bash
./run.sh
```

**Output:**
```
√ Connected to GitHub

Current runner version: '2.311.0'
Listening for Jobs
```

**Run as Background Service (Persist Across Reboots):**
```bash
sudo ./svc.sh install
sudo ./svc.sh start
sudo ./svc.sh status
```

**Verify on GitHub:**
```
Settings → Actions → Runners → Status: Idle (green dot)
```

### Example 6: Configuring GitHub Secrets

**Required Secrets List:**
1. `AWS_ACCESS_KEY_ID`
2. `AWS_SECRET_ACCESS_KEY`
3. `AWS_DEFAULT_REGION`
4. `ECR_REPO`
5. `PINECONE_API_KEY`
6. `OPENAI_API_KEY`

**Step-by-Step for Each Secret:**

**Example: AWS_ACCESS_KEY_ID**
```
1. GitHub repo → Settings → Secrets and variables → Actions
2. Click "New repository secret"
3. Name: AWS_ACCESS_KEY_ID
4. Secret: AKIAIOSFODNN7EXAMPLE (from IAM CSV)
5. Click "Add secret"
```

**Example: AWS_DEFAULT_REGION**
```
Name: AWS_DEFAULT_REGION
Secret: ap-south-1
```

**Region Codes Reference:**
```
Mumbai: ap-south-1
N. Virginia: us-east-1
Oregon: us-west-2
Frankfurt: eu-central-1
Sydney: ap-southeast-2
```

**Example: ECR_REPO**
```
Name: ECR_REPO
Secret: medical-chatbot
(Just repository name, not full URI)
```

**Verification:**
After adding all secrets, list should show:
```
AWS_ACCESS_KEY_ID        ***
AWS_SECRET_ACCESS_KEY    ***
AWS_DEFAULT_REGION       ***
ECR_REPO                 ***
OPENAI_API_KEY           ***
PINECONE_API_KEY         ***
```

**Common Mistakes:**
- **Trailing spaces**: `AKIAIOSFODN ` (space at end) → authentication fails
- **Quotes included**: `"sk-proj-abc123"` → API rejects key format
- **Wrong capitalization**: `Aws_Access_Key_Id` ≠ `AWS_ACCESS_KEY_ID`
- **Expired keys**: IAM keys rotated but secrets not updated

### Example 7: Triggering CI/CD Deployment

**Pre-Deployment Checklist:**
- ✅ Dockerfile created in project root
- ✅ .dockerignore excludes venv/, __pycache__/, .env
- ✅ .github/workflows/main.yml configured
- ✅ GitHub Secrets set (6 total)
- ✅ Self-hosted runner online (green dot)
- ✅ Pinecone index populated (vector embeddings uploaded)

**Deployment Command:**
```bash
# Ensure all changes committed
git add .
git commit -m "CI/CD: Add deployment configuration"
git push origin main
```

**GitHub Actions Monitoring:**
```
GitHub repo → Actions tab → See workflow running
```

**Workflow Stages:**

**Stage 1: Continuous Integration (5-8 minutes)**
```
✓ Checkout code (5s)
✓ Configure AWS credentials (2s)
✓ Login to ECR (3s)
✓ Build Docker image (4m 30s)
  - Downloading base image (30s)
  - Installing pip packages (3m 45s)
  - Copying source code (15s)
✓ Push image to ECR (2m 15s)
  - Compressing layers (45s)
  - Uploading 1.2GB (1m 30s)
```

**Stage 2: Continuous Deployment (2-3 minutes)**
```
✓ Configure AWS credentials (2s)
✓ Login to ECR (3s)
✓ Pull Docker image from ECR (1m 45s)
✓ Stop old container (5s)
✓ Start new container (10s)
✓ Health check (port 8080 responsive) (15s)
```

**Success Indicators:**
- ✅ Green checkmark on all steps
- ✅ Runner logs show: "Successfully built" and "Successfully tagged"
- ✅ ECR shows image with `latest` tag, timestamp = now
- ✅ EC2 terminal: `docker ps` shows container running

**Accessing Deployed Application:**
```
1. AWS Console → EC2 → Instances
2. Copy Public IPv4 address: 13.126.45.67
3. Browser: http://13.126.45.67:8080
4. See: Medical chatbot UI (Chainlit interface)
```

**Testing:**
```
User: What is acne?
Bot: Acne is a common skin condition characterized by pimples, blackheads, and whiteheads. It occurs when hair follicles become clogged with oil and dead skin cells. Treatment options include topical retinoids, benzoyl peroxide, and antibiotics. For severe cases, consult a dermatologist for prescription medications like isotretinoin.
```

### Example 8: Port Mapping Configuration

**Problem:**
After deployment, accessing `http://13.126.45.67:8080` shows "Connection refused" or times out.

**Root Cause:**
EC2 Security Group blocks port 8080 by default (only ports 22, 80, 443 allowed).

**Solution: Add Inbound Rule**

**Step 1: Navigate to Security Groups**
```
EC2 Console → Instance → Security tab → Security groups → Click group ID
```

**Step 2: Edit Inbound Rules**
```
Security Groups → Inbound rules → Edit inbound rules → Add rule
```

**Configuration:**
- **Type**: Custom TCP
- **Port range**: 8080
- **Source**: 0.0.0.0/0 (anywhere IPv4)
- **Description**: "Medical chatbot web interface"

**Security Considerations:**
- **0.0.0.0/0**: Anyone on internet can access (appropriate for public chatbot)
- **My IP**: Restrict to your IP (for private testing before launch)
- **Security Group**: Reference another SG (for internal microservices)

**Alternative: Use Standard HTTP Port 80**
```dockerfile
# app.py
app.run(host="0.0.0.0", port=80)
```

**Docker run command:**
```bash
docker run -p 80:80 medical-chatbot
```

**Benefit**: No security group change needed (port 80 allowed by default)
**Drawback**: Requires root privileges in container

**Production Best Practice: ALB + Multiple EC2**
```
User → ALB (port 443 HTTPS) → Target Group → EC2 instances (port 8080)
```

**Benefits:**
- SSL/TLS termination at ALB (free certificate via AWS Certificate Manager)
- Automatic scaling (add/remove EC2s based on traffic)
- Health checks (ALB removes unhealthy instances automatically)
- Single endpoint (users don't see individual EC2 IPs)

## Trade-offs & Pitfalls: Production Deployment Challenges

### Trade-off 1: t2.large vs ml.g5.xlarge for LLM Inference

| Aspect | t2.large (CPU) | ml.g5.xlarge (GPU) | Recommendation |
|--------|----------------|---------------------|----------------|
| **Cost** | $67/month | $730/month | CPU for OpenAI/Pinecone, GPU for local LLMs |
| **Setup complexity** | Low (apt install) | High (CUDA, cuDNN drivers) | CPU easier for beginners |
| **LLM inference** | 5-10s (OpenAI API) | 0.5-1s (local Llama 2) | GPU if <1s response required |
| **Concurrent users** | 10-50 (API rate limits) | 5-10 (GPU memory limits) | CPU better for many users |
| **Cold start** | Instant | 30s (model loading) | CPU for intermittent traffic |
| **Scaling strategy** | Horizontal (add EC2s) | Vertical (bigger GPU) | CPU more flexible |

**Decision Matrix:**
- **OpenAI-based apps**: t2.large sufficient (API handles compute)
- **Local LLM with <10 users**: ml.g5.xlarge (dedicated GPU per user)
- **Local LLM with >50 users**: Multi-node GPU cluster (beyond this tutorial)
- **Cost-sensitive startups**: t2.large + OpenAI (predictable costs)

### Trade-off 2: GitHub Actions Runners: Hosted vs Self-Hosted

| Feature | GitHub-Hosted | Self-Hosted (EC2) | Winner |
|---------|---------------|-------------------|--------|
| **Setup effort** | Zero | 30 minutes | Hosted (convenience) |
| **Cost** | Free (2000 min/month) | $67/month | Hosted (if <33 hours deploy/month) |
| **Build speed** | 2-core, no Docker cache | 2-core, Docker cache | Self-hosted (5x faster rebuilds) |
| **GPU support** | No | Yes (ml.g5.xlarge) | Self-hosted (only option) |
| **Persistent storage** | No (ephemeral) | Yes (models, logs) | Self-hosted (stateful workflows) |
| **Security** | Isolated VMs | Your network | Hosted (less attack surface) |
| **Scaling** | Automatic (unlimited) | Manual (add EC2s) | Hosted (elastic) |

**Use GitHub-Hosted When:**
- Simple web apps without heavy dependencies
- Public open-source projects (free unlimited minutes)
- Security-critical workloads (isolated environments)

**Use Self-Hosted When:**
- Docker image caching saves >10 minutes per build
- GPU required for training/fine-tuning in CI/CD
- Downloading large models (Llama 2 13GB) on every build
- Cost: >2000 minutes/month (break-even point)

### Pitfall 1: Docker Image Size Explosion

**Symptom:**
First deployment takes 45 minutes, subsequent deployments 40 minutes (no improvement).

**Problem:**
```dockerfile
FROM python:3.10  # 1.2GB base image
RUN pip install torch torchvision  # +2.5GB (includes CUDA)
COPY llama-2-7b-model.bin .  # +13GB model file
# Total: 16.7GB image
```

**Impact:**
- ECR push: 16.7GB × $0.09/GB = $1.50 per deployment
- ECR storage: 16.7GB × $0.10/GB/month = $1.67/month
- EC2 pull: 16.7GB × 5 min = 8 min at 35 Mbps
- Total time: Build (15 min) + Push (10 min) + Pull (8 min) = 33 min

**Solution 1: Use Slim Base Images**
```dockerfile
FROM python:3.10-slim-buster  # 120MB (vs 1.2GB)
```

**Solution 2: Exclude Models from Image**
```dockerfile
# .dockerignore
models/
*.bin
*.safetensors

# app.py - download on first run
if not os.path.exists("/opt/models/llama-2"):
    download_model("meta-llama/Llama-2-7b-hf", cache_dir="/opt/models")
```

**Solution 3: Multi-Stage Build**
```dockerfile
FROM python:3.10 AS builder
RUN pip install --user torch transformers

FROM python:3.10-slim
COPY --from=builder /root/.local /root/.local
# Result: 800MB (vs 3.7GB)
```

**Benchmark:**
- Before: 16.7GB image, 33 min deployment
- After: 1.2GB image, 8 min deployment (4x faster, 14x smaller)

### Pitfall 2: Environment Variables Not Injected

**Symptom:**
Application starts but crashes with `KeyError: 'OPENAI_API_KEY'`.

**Problem:**
```yaml
# ❌ Wrong: Secrets not passed to container
- name: Run New Container
  run: docker run -d medical-chatbot
```

**Root Cause:**
Docker containers have isolated environments. Secrets in GitHub Actions workflow don't automatically transfer to container.

**Solution:**
```yaml
# ✅ Correct: Inject via -e flags
- name: Run New Container
  env:
    OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
    PINECONE_API_KEY: ${{ secrets.PINECONE_API_KEY }}
  run: |
    docker run -d \
      -e OPENAI_API_KEY=$OPENAI_API_KEY \
      -e PINECONE_API_KEY=$PINECONE_API_KEY \
      medical-chatbot
```

**Verification:**
```bash
# Inside container
docker exec -it medical-chatbot env | grep API_KEY
OPENAI_API_KEY=sk-proj-abc123...
PINECONE_API_KEY=pc-def456...
```

**Alternative: Environment File**
```bash
# .env.production (created by workflow)
OPENAI_API_KEY=sk-proj-abc123...
PINECONE_API_KEY=pc-def456...

# Docker run with env file
docker run -d --env-file .env.production medical-chatbot
```

### Pitfall 3: Port Conflicts with Existing Containers

**Symptom:**
```
Error response from daemon: driver failed programming external connectivity:
Bind for 0.0.0.0:8080 failed: port is already allocated
```

**Problem:**
Previous deployment didn't stop old container, new container can't bind to port 8080.

**Solution 1: Stop and Remove Old Container**
```yaml
- name: Stop Old Container
  run: |
    docker stop medical-chatbot || true
    docker rm medical-chatbot || true
```

**Why `|| true`:**
- First deployment: No container exists, `docker stop` fails
- Without `|| true`: Workflow fails with "No such container"
- With `|| true`: Command fails gracefully, workflow continues

**Solution 2: Prune All Stopped Containers**
```bash
docker container prune -f
# Removes all stopped containers (frees disk space)
```

**Solution 3: Use Unique Container Names**
```yaml
run: |
  TIMESTAMP=$(date +%Y%m%d%H%M%S)
  docker run -d --name medical-chatbot-$TIMESTAMP medical-chatbot
  
  # Stop previous versions
  docker ps -a | grep medical-chatbot | grep -v $TIMESTAMP | awk '{print $1}' | xargs docker stop
```

**Production Pattern: Blue-Green Deployment**
```yaml
# Start new container on port 8081 (green)
docker run -d -p 8081:8080 --name chatbot-green medical-chatbot

# Health check
curl http://localhost:8081/health

# Update load balancer to route to 8081
# Wait 30s for in-flight requests to complete

# Stop old container on port 8080 (blue)
docker stop chatbot-blue && docker rm chatbot-blue

# Rename green to blue for next deployment
docker rename chatbot-green chatbot-blue
```

### Pitfall 4: No Rollback Strategy

**Symptom:**
New deployment introduced bug, application crashes, but no way to restore previous version.

**Problem:**
```yaml
# Always overwrites 'latest' tag, loses previous version
docker build -t medical-chatbot:latest .
docker push ecr-registry/medical-chatbot:latest
```

**Solution 1: Git SHA Tagging**
```yaml
- name: Build Docker Image
  run: |
    GIT_SHA=$(git rev-parse --short HEAD)
    docker build -t $ECR_REGISTRY/$ECR_REPO:$GIT_SHA .
    docker tag $ECR_REGISTRY/$ECR_REPO:$GIT_SHA $ECR_REGISTRY/$ECR_REPO:latest
    docker push $ECR_REGISTRY/$ECR_REPO:$GIT_SHA
    docker push $ECR_REGISTRY/$ECR_REPO:latest
```

**Rollback Command:**
```bash
# Find previous working version
aws ecr list-images --repository-name medical-chatbot

# Deploy specific version
docker pull ecr-registry/medical-chatbot:abc123f
docker stop medical-chatbot
docker run -d -p 8080:8080 --name medical-chatbot ecr-registry/medical-chatbot:abc123f
```

**Solution 2: Keep Last 5 Versions**
```yaml
- name: Prune Old Images
  run: |
    # Delete images older than 5 versions
    aws ecr describe-images \
      --repository-name medical-chatbot \
      --query 'sort_by(imageDetails,& imagePushedAt)[:-5].[imageDigest]' \
      --output text | \
    while read digest; do
      aws ecr batch-delete-image \
        --repository-name medical-chatbot \
        --image-ids imageDigest=$digest
    done
```

### Pitfall 5: Forgot to Populate Pinecone Index Before Deployment

**Symptom:**
Application starts successfully but returns empty responses:
```
User: What is diabetes?
Bot: I don't have information about that.
```

**Root Cause:**
Pinecone index empty (no vector embeddings uploaded yet).

**Verification:**
```python
import pinecone
pinecone.init(api_key="...")
index = pinecone.Index("medical-qa")
print(index.describe_index_stats())
# {'total_vector_count': 0}  ← Problem!
```

**Solution:**
```bash
# Run store_index.py BEFORE deploying
python store_index.py

# Verify embeddings uploaded
python -c "import pinecone; pinecone.init(api_key='...'); print(pinecone.Index('medical-qa').describe_index_stats())"
# {'total_vector_count': 7220, 'dimension': 384}  ← Good!
```

**Automation: Add to CI/CD**
```yaml
- name: Check Pinecone Index
  run: |
    INDEX_COUNT=$(python -c "import pinecone; pinecone.init(api_key='${{ secrets.PINECONE_API_KEY }}'); print(pinecone.Index('medical-qa').describe_index_stats()['total_vector_count'])")
    if [ "$INDEX_COUNT" -lt 1000 ]; then
      echo "Error: Pinecone index has only $INDEX_COUNT vectors (expected >7000)"
      exit 1
    fi
```

### Pitfall 6: Cost Overruns from Forgotten Instances

**Symptom:**
AWS bill shows $450 charge for EC2 when expecting $67.

**Problem:**
```
3 EC2 instances running simultaneously:
- medical-chatbot-server (intentional): $67
- test-deployment-old (forgot to terminate): $67
- gpu-experiment-instance (ml.g5.xlarge, forgot to stop): $730
Total: $864/month
```

**Prevention:**
```bash
# Set billing alarm (AWS Console → Billing → Budgets)
Name: Monthly EC2 Budget
Amount: $100
Alert: email@example.com when 80% ($80) exceeded
```

**Automated Cleanup:**
```yaml
# .github/workflows/cleanup.yml (runs daily)
name: Cleanup Unused Resources
on:
  schedule:
    - cron: '0 2 * * *'  # 2 AM UTC daily

jobs:
  cleanup:
    runs-on: ubuntu-latest
    steps:
      - name: Stop Non-Production Instances
        run: |
          aws ec2 describe-instances \
            --filters "Name=tag:Environment,Values=test" \
                      "Name=instance-state-name,Values=running" \
            --query 'Reservations[].Instances[].InstanceId' \
            --output text | \
          xargs -r aws ec2 stop-instances --instance-ids
```

**Monthly Review Checklist:**
- ✅ EC2 instances: Terminate unused (test, staging environments)
- ✅ ECR images: Delete all except latest 5 versions
- ✅ EBS volumes: Delete unattached volumes (orphaned from deleted EC2s)
- ✅ Elastic IPs: Release unassociated IPs ($0.005/hour = $3.60/month each)
- ✅ CloudWatch logs: Set retention to 7 days (default: indefinite storage)

## Mental Models: Understanding Deployment Concepts

### Analogy 1: Docker as Shipping Container

**Traditional Deployment (Pre-Docker):**
- **Scenario**: You ship furniture (application code) overseas
- **Problem**: Fragile items break in transit (dependencies conflict with server OS)
- **Recipient**: Spends 2 hours assembling (installing Python, pip packages, configuring)
- **Result**: Instructions unclear, furniture incomplete (app won't start)

**Docker Deployment:**
- **Container**: Pre-assembled furniture in standardized shipping container
- **Recipient**: Opens container, furniture ready to use (docker run)
- **Guarantee**: If it works in your house (local), works in their house (production)
- **Standard Size**: All containers fit on same ship (EC2 runs any Docker image)

**Key Insight**: Docker packages application + dependencies + configuration as single unit. "Works on my machine" becomes "works everywhere."

### Analogy 2: CI/CD as Assembly Line

**Manual Deployment (Factory Worker):**
- Worker receives blueprint (code from developer)
- Manually assembles product (builds application)
- Quality checks each step (runs tests)
- Packages product (creates deployment package)
- Ships to warehouse (uploads to server)
- **Time**: 3 hours, **Error rate**: 15% (human mistakes)

**CI/CD Pipeline (Automated Assembly Line):**
- Blueprint arrives (git push)
- Robots assemble (GitHub Actions builds Docker image)
- Sensors check quality (automated tests)
- Conveyor packages (pushes to ECR)
- Delivery truck ships (deploys to EC2)
- **Time**: 15 minutes, **Error rate**: 0.1% (consistent automation)

**Key Insight**: Automation eliminates human error, drastically reduces deployment time, enables multiple deployments per day.

### Analogy 3: ECR as Private Warehouse

**Public Docker Hub (Public Warehouse):**
- Anyone can enter and take products (public images)
- Your proprietary designs visible to competitors
- Risk: Someone tampers with your products (malicious image modification)

**ECR (Private Warehouse with Security):**
- Locked building, only you have key (IAM authentication)
- Your designs protected (private repository)
- Surveillance cameras (audit logs track who accessed what)
- Insurance (AWS SLA guarantees 99.9% availability)

**Key Insight**: Public Docker Hub fine for open-source projects. Commercial applications require private registry like ECR to protect IP and control access.

### Analogy 4: EC2 as Rented Office Space

**Traditional Server (Buying Office Building):**
- **Upfront cost**: $500K building purchase
- **Maintenance**: Your team fixes HVAC, plumbing, electricity
- **Utilization**: Offices half-empty (servers idle 60% of time)
- **Scaling**: Takes 6 months to build new wing (add capacity)

**EC2 (Renting Office with Flexible Lease):**
- **Pay-as-you-go**: $67/month for space you need now
- **Maintenance**: Landlord (AWS) handles infrastructure
- **Utilization**: Rent exactly what you use (auto-scaling)
- **Scaling**: Add/remove offices in 60 seconds (launch/terminate instances)

**Key Insight**: Cloud computing (EC2) converts capital expense (buying servers) to operational expense (renting compute). Start small, scale as you grow.

### Analogy 5: GitHub Secrets as Safe Deposit Box

**Bad Practice (Wallet in Pocket):**
- API keys in code (wallet visible to pickpockets)
- Anyone with GitHub access sees secrets (anyone who sees you has wallet)
- Accidental exposure via screenshots, logs (wallet falls out)

**GitHub Secrets (Bank Safe Deposit Box):**
- Keys stored encrypted (locked box, only bank manager has master key)
- Access controlled (only authorized GitHub Actions can retrieve)
- Audit trail (log who accessed box and when)
- Revocable (rotate keys, old ones no longer work)

**Key Insight**: Treat API keys like cash—never leave visible in code. Use secrets management (GitHub Secrets, AWS Secrets Manager) as secure vault.

### Analogy 6: Zero-Downtime Deployment as Highway Resurfacing

**Manual Deployment (Close Highway):**
1. Shut down all lanes (stop application)
2. Repave road (deploy new code)
3. Reopen lanes (restart application)
4. **Impact**: 3-hour traffic jam (users see 503 errors)

**Zero-Downtime Deployment (Rolling Work Zone):**
1. Keep 3 lanes open (old version serves users)
2. Repave 1 lane at a time (deploy new container)
3. Redirect traffic to new lane (load balancer routes to new version)
4. Close old lanes when empty (graceful shutdown of old containers)
5. **Impact**: No traffic jam (users never notice deployment)

**Key Insight**: Production deployments must never interrupt users. Blue-green deployment, rolling updates, and canary releases enable zero-downtime updates.

## Key Takeaways: Production Deployment Mastery

### Architecture & Infrastructure

**1. Docker solves "works on my machine" problem**
- Packages application + dependencies + configuration as single image
- Guarantees consistency across dev, staging, production environments
- Reduces deployment failures from 15% (manual) to <1% (containerized)

**2. ECR provides private Docker image storage**
- Alternative to public Docker Hub (protects proprietary code)
- Integrates seamlessly with AWS services (IAM, EC2, ECS)
- Pricing: $0.10/GB/month storage + $0.09/GB data transfer

**3. EC2 instances come in CPU and GPU variants**
- CPU (t2.large): $67/month, suitable for API-based LLMs (OpenAI, Anthropic)
- GPU (ml.g5.xlarge): $730/month, required for local LLM inference (Llama 2, Mistral)
- Auto-scaling groups distribute traffic across multiple instances

**4. IAM policies follow least-privilege principle**
- Start with full access for setup, restrict after deployment works
- Separate users for CI/CD (ECR + EC2) vs humans (console access)
- Rotate access keys every 90 days (compliance requirement)

**5. Security groups act as instance-level firewalls**
- Default: Only SSH (22) allowed, block all other ports
- Must explicitly allow HTTP (80), HTTPS (443), custom ports (8080)
- Restrict SSH to "My IP" only (prevents unauthorized access)

### CI/CD Pipeline Design

**6. GitHub Actions workflows consist of jobs and steps**
- Jobs run in parallel (unless `needs:` dependency specified)
- Steps execute sequentially within a job
- Workflow triggers: push, pull_request, schedule, manual dispatch

**7. Self-hosted runners provide persistent Docker cache**
- GitHub-hosted: Ephemeral VMs, rebuild from scratch every time
- Self-hosted: Your EC2, caches pip packages and Docker layers (5x faster)
- GPU support: Only available with self-hosted runners

**8. GitHub Secrets encrypt sensitive data**
- AES-256 encryption at rest, HTTPS in transit
- Never displayed after creation (shown as ***)
- Access logged in audit trail (compliance requirement)

**9. Workflow YAML requires exact syntax**
- Indentation matters (2 spaces, not tabs)
- `${{ secrets.NAME }}` syntax for secret interpolation
- `|` for multi-line commands, `>` for wrapped strings

**10. Environment variables must be explicitly passed to containers**
- Secrets in GitHub Actions ≠ environment variables in Docker
- Use `docker run -e KEY=$VALUE` or `--env-file` to inject
- Verify with `docker exec container env | grep KEY`

### Docker Best Practices

**11. Base image choice impacts image size dramatically**
- `python:3.10` (1.2GB) vs `python:3.10-slim` (120MB) → 10x difference
- Slim images lack build tools (gcc, make), install only if needed
- Alpine Linux (5MB) smallest but incompatible with many Python packages

**12. Layer caching accelerates rebuilds**
- Docker reuses unchanged layers (COPY requirements.txt before source code)
- First build: 15 minutes (installs PyTorch, transformers)
- Subsequent builds: 30 seconds (reuses cached layers)

**13. .dockerignore prevents bloated images**
- Exclude venv/, __pycache__/, .git/ (reduces image by 500MB)
- Exclude model files (download at runtime, not bake into image)
- Similar to .gitignore but for Docker build context

**14. Multi-stage builds minimize final image size**
- Stage 1: Build dependencies (includes gcc, headers)
- Stage 2: Copy only compiled artifacts (excludes build tools)
- Result: 800MB final image vs 3.7GB single-stage

**15. Health checks enable graceful failover**
```dockerfile
HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
  CMD curl -f http://localhost:8080/health || exit 1
```
- Load balancer removes unhealthy instances automatically
- Prevents routing traffic to crashing containers

### Deployment Strategies

**16. Blue-green deployment eliminates downtime**
- Blue: Current production version (serving users)
- Green: New version (deploying and testing)
- Cutover: Switch load balancer to green, keep blue as rollback
- Benefit: Instant rollback if green has issues

**17. Git SHA tagging enables version tracking**
- Tag images with commit hash (e.g., `medical-chatbot:abc123f`)
- Enables rollback to any previous version
- Audit trail: Trace deployed version to exact source code

**18. Image retention policies prevent storage costs**
- Keep last 5 versions (cover 99% of rollback scenarios)
- Delete older images (saves ECR storage fees)
- Automated via AWS ECR lifecycle policies

**19. Port mapping connects container to host network**
- Container port 8080 isolated from host by default
- `-p 8080:8080` maps host:container ports
- Security group must also allow port 8080 inbound

**20. Container naming enables zero-downtime updates**
- Stop old `medical-chatbot` container
- Start new `medical-chatbot` container (same name)
- Alternative: Timestamp suffixes for parallel deployments

### Cost Optimization

**21. Billing alarms prevent surprise charges**
- Set budget: $100/month with 80% threshold alert
- Receive email when forecast exceeds budget
- Catch forgotten instances before month-end bill

**22. EC2 reserved instances save 40-60% for long-term workloads**
- On-demand: $67/month, pay-as-you-go
- 1-year reserved: $40/month (40% savings)
- 3-year reserved: $27/month (60% savings)
- Commitment: Must use instance for reservation period

**23. Auto-scaling matches cost to demand**
- Scale out: Add EC2s when CPU > 70% (handle traffic spikes)
- Scale in: Remove EC2s when CPU < 30% (reduce costs)
- Schedule: Scale down during nights/weekends if traffic low

**24. ECR image scanning detects vulnerabilities**
- Free scan on push (checks for CVEs in base image and packages)
- Critical findings: Upgrade Python, OpenSSL, requests library
- Compliance requirement for healthcare, finance applications

**25. Spot instances reduce costs by 70% for fault-tolerant workloads**
- Normal: $67/month for t2.large
- Spot: $20/month (AWS sells spare capacity at discount)
- Caveat: Can be terminated with 2-minute notice (not for production)

### Security & Compliance

**26. Never commit secrets to git**
- Use environment variables (os.getenv) not hardcoded strings
- Secrets in git history visible forever (even after deletion)
- Tools: git-secrets, truffleHog scan for leaked credentials

**27. Least-privilege IAM policies minimize breach impact**
- Specific actions: `ecr:PutImage` not `ecr:*`
- Specific resources: ARN of exact repository not `*`
- Conditions: Limit by source IP, time of day if needed

**28. VPC security groups are stateful**
- Inbound rule: Allow port 8080 from 0.0.0.0/0
- Outbound: Automatically allows return traffic (no explicit rule needed)
- Contrast: Network ACLs are stateless (require explicit inbound + outbound)

**29. SSL/TLS certificates are free via AWS Certificate Manager**
- Generate certificate for domain (e.g., chatbot.example.com)
- Attach to Application Load Balancer (terminates HTTPS)
- Auto-renews before expiration (no manual intervention)

**30. CloudWatch Logs track application behavior**
- Container stdout/stderr automatically sent to CloudWatch
- Retention: Set 7 days (indefinite storage costs $0.50/GB/month)
- Alarms: Trigger on error rate > 5% (sends email/SMS notification)

### Testing & Monitoring

**31. Health check endpoints enable automated monitoring**
```python
@app.route('/health')
def health():
    return {'status': 'ok', 'version': '1.0.0'}, 200
```
- Load balancer checks every 30 seconds
- 3 consecutive failures → instance marked unhealthy

**32. Integration tests run in CI before deployment**
```yaml
- name: Run Tests
  run: |
    pytest tests/
    if [ $? -ne 0 ]; then exit 1; fi
```
- Unit tests: Fast (10s), test individual functions
- Integration tests: Slow (2m), test full API endpoints

**33. Canary deployments reduce risk**
- Deploy new version to 10% of instances first
- Monitor error rate, latency for 30 minutes
- If metrics healthy, roll out to remaining 90%

**34. Rollback procedures must be tested regularly**
- Quarterly drill: Deploy intentionally broken version
- Practice: Identify issue, execute rollback, verify restoration
- Document: Update runbook with lessons learned

**35. CloudWatch dashboards visualize key metrics**
- CPU utilization (target: 40-70% average)
- Memory usage (alert if > 85% for 5 minutes)
- Request latency (p50, p95, p99 percentiles)
- Error rate (4xx errors user mistakes, 5xx server issues)

### Advanced Topics

**36. ECS (Elastic Container Service) simplifies orchestration**
- Manages multiple containers across multiple EC2s
- Auto-replaces crashed containers (self-healing)
- Integrates with ALB for automatic load balancing

**37. EKS (Elastic Kubernetes Service) for complex microservices**
- Industry-standard container orchestration
- Supports multi-region, multi-cloud deployments
- Steep learning curve (overkill for single-container apps)

**38. Lambda offers serverless alternative**
- Pay per invocation ($0.20 per 1M requests)
- No server management (AWS handles scaling automatically)
- Cold start penalty: 1-3s first invocation (problematic for LLMs)

**39. Fargate removes EC2 management burden**
- Serverless containers (no EC2 instances to configure)
- Pay for vCPU and memory per second
- 20% more expensive than EC2 but zero management overhead

**40. Terraform enables infrastructure-as-code**
- Define EC2, ECR, ALB in declarative config files
- Version control infrastructure (track changes over time)
- Reproducible: Spin up staging environment identical to prod

---

**Chapter Complete**: You've mastered AWS deployment with Docker, ECR, EC2, and GitHub Actions. Next chapter covers LLMOps platforms (Vertex AI, AWS Bedrock) for deploying open-source LLMs cost-effectively.
