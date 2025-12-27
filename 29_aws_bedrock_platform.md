# Chapter 29: AWS Bedrock Platform - Foundation Model Integration

## 1. Concept Overview

Amazon Bedrock represents AWS's entry into the managed LLMOps platform space, offering API access to foundation models from multiple providers without infrastructure management overhead. Unlike hosting open-source models on EC2 instances or SageMaker endpoints (which require GB-scale downloads, GPU provisioning, and manual scaling), Bedrock provides serverless access to Claude, Llama, Mistral, and Amazon's Titan models through simple API calls. This chapter explores the platform architecture that eliminates the "20-minute model download, 30-minute warmup, $5/hour GPU cost" problem endemic to self-hosted deployments.

The core value proposition centers on three problems: First, **model access friction**—downloading Llama 2 70B from Hugging Face requires 138GB storage and 15+ minutes even on fast connections, followed by quantization decisions and VRAM allocation puzzles. Second, **inference latency variability**—self-hosted models on CPU machines produce 2-5 tokens/second (40-100 seconds for 200-token responses), while GPU-accelerated deployments require $2-8/hour compute costs. Third, **multi-model complexity**—supporting Claude for reasoning tasks, Titan for embeddings, and Stable Diffusion for images traditionally requires three separate infrastructure stacks. Bedrock consolidates these into a unified API with sub-second cold start times and per-token pricing ($0.00015-0.003 per 1K tokens depending on model).

Consider the authentication and deployment workflow: Traditional AWS services like EC2 or Lambda require IAM role configuration, security group setup, VPC networking, and CloudWatch logging integration—often 30-50 lines of Terraform or CloudFormation. Bedrock reduces this to `boto3.client('bedrock-runtime', region_name='us-east-1')` with existing IAM credentials, immediately accessing 15+ foundation models. The tutorial demonstrates this transition from "infrastructure-first" to "API-first" thinking, showing how a 200-line local chatbot (Streamlit + Langchain + boto3) can replace what previously required Dockerized model servers, load balancers, and autoscaling groups.

**Real-world scenario**: A startup building a legal document analysis tool needs Claude 3 for contract review (high reasoning capability), Titan Embeddings for semantic search (768-dimensional vectors), and Llama 2 for cost-efficient summarization (cheaper than GPT-4). Self-hosting requires: (1) Three separate model servers with different library dependencies (transformers vs. anthropic SDK vs. custom inference code), (2) Approximately 250GB combined storage for model weights, (3) GPU provisioning strategy balancing cost vs. latency, (4) Monitoring infrastructure tracking per-model health. Bedrock alternative: Three `model_id` strings in configuration, zero infrastructure code, automatic failover across availability zones, and unified CloudWatch metrics. This represents the shift from "DevOps-heavy LLM deployment" to "configuration-driven foundation model consumption."

The tutorial progression maps the complete adoption journey: Model access requests (administrative approval flow taking 5-30 minutes), IAM user creation with Bedrock-specific permissions (principle of least privilege), AWS CLI configuration for local development (storing credentials in `~/.aws/credentials`), Python SDK integration with boto3 and Langchain wrappers, and finally Streamlit UI construction for end-user interaction. Each step removes a traditional barrier—no Docker knowledge required, no GPU selection decisions, no model quantization trade-offs, no autoscaling configuration. The resulting application architecture (100 lines of Python vs. 1000+ lines of infrastructure code) enables rapid prototyping while maintaining production-grade reliability through AWS's managed service guarantees.

## 2. Core Theory

### Platform Architecture and Service Model

AWS Bedrock implements a **multi-tenant foundation model serving platform** where models from Anthropic (Claude), Meta (Llama), AI21 Labs (Jurassic), Cohere (Command), Stability AI (Stable Diffusion), and Amazon (Titan) run on AWS-managed infrastructure with API-based access. The architecture separates three layers: (1) **Control plane**: Model catalog, access management, fine-tuning job orchestration, (2) **Data plane**: Inference endpoints with auto-scaling and regional redundancy, (3) **Integration plane**: CloudWatch logging, VPC endpoints for private connectivity, AWS PrivateLink for secure access.

**Key distinction from alternatives**: Vertex AI (Google) requires Google Cloud Platform account and lacks Claude models; Azure OpenAI Service provides only OpenAI models with quota restrictions; Bedrock offers 15+ models from 6+ providers under unified SLA. The pricing model follows per-token consumption ($0.00015 for Titan Text Lite input tokens, $0.002 for Titan Text Express, up to $0.024 for Claude 3 Opus) rather than hourly compute charges, eliminating idle capacity costs inherent to self-hosted deployments.

**Authentication flow** follows AWS IAM standard pattern:
1. **IAM User Creation**: Create user with `AmazonBedrockFullAccess` policy (or custom policy scoping specific model access)
2. **Access Key Generation**: Programmatic access requires Access Key ID + Secret Access Key pair (never share these credentials)
3. **Credential Configuration**: Two options—(a) AWS CLI: `aws configure` stores in `~/.aws/credentials`, (b) Environment variables: `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`
4. **Regional Selection**: Bedrock availability varies by region (us-east-1, us-west-2, eu-west-1 have broadest model catalog)
5. **Model Access Request**: First-time users must request access for each model family (approval typically instant for Titan, 5-30 minutes for third-party models)

### Model Catalog and Selection Framework

Bedrock's foundation model catalog spans multiple categories with distinct capabilities:

**Text Generation Models**:
- **Claude 3 Family** (Anthropic): Haiku (fastest, $0.00025 input/$0.00125 output per 1K tokens), Sonnet (balanced, $0.003/$0.015), Opus (highest capability, $0.015/$0.075). Context window: 200K tokens. Strengths: Complex reasoning, following instructions precisely, handling ambiguity.
- **Llama 2 Family** (Meta): 13B ($0.00075/$0.001), 70B ($0.00195/$0.00256). Context window: 4K tokens. Strengths: Open weights enable customization, strong performance relative to cost, extensive community fine-tunes.
- **Titan Text Family** (Amazon): G1 Express ($0.0002/$0.0006), G1 Lite ($0.00015/$0.0002). Context window: 8K tokens. Strengths: Low latency for simple tasks, tight AWS integration, competitive pricing for straightforward use cases.
- **Jurassic-2 Family** (AI21): Ultra ($0.0188/$0.0188), Mid ($0.0125/$0.0125). Context window: 8K tokens. Strengths: Multilingual support, instruction following, zero-shot learning.

**Embedding Models**:
- **Titan Embeddings G1**: 768 dimensions, $0.0001 per 1K tokens. Optimized for semantic search, clustering, recommendation systems.
- **Cohere Embed**: Multiple languages, 1024 dimensions, $0.0001 per 1K tokens. Strong performance on retrieval benchmarks.

**Image Generation**:
- **Stable Diffusion XL**: $0.04 per image (1024x1024). 50-step generation in 3-5 seconds.
- **Titan Image Generator**: $0.008 per image (1024x1024). Integrated content moderation, AWS-native features.

**Decision Matrix**: Choose Claude for complex reasoning requiring multi-step logic (legal analysis, code generation with context), Llama for high-throughput scenarios where cost matters (content moderation, simple classification), Titan for AWS-native integrations requiring lowest latency (real-time chatbots, high-volume APIs).

### boto3 Client Architecture

The Python SDK access pattern uses boto3's service client abstraction:

```python
import boto3

# Create Bedrock runtime client
bedrock_client = boto3.client(
    service_name='bedrock-runtime',  # Runtime for inference; 'bedrock' for management
    region_name='us-east-1',          # Model availability varies by region
    aws_access_key_id='AKIAIOSFODNN7EXAMPLE',      # From IAM user
    aws_secret_access_key='wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY'
)

# Invoke model with text prompt
response = bedrock_client.invoke_model(
    modelId='meta.llama2-13b-chat-v1',  # Model identifier from catalog
    body=json.dumps({
        'prompt': 'Explain quantum computing',
        'max_gen_len': 512,
        'temperature': 0.7
    })
)

result = json.loads(response['body'].read())
```

**Key parameters**:
- `service_name='bedrock-runtime'`: Inference operations; `bedrock` for model management, fine-tuning jobs
- `modelId`: Format is `provider.model-variant`, e.g., `anthropic.claude-3-sonnet-20240229-v1:0`
- `body`: JSON payload varies by model—Llama uses `prompt`, Claude uses `messages` array, Titan uses different schema
- `temperature` (0.0-1.0): Controls randomness—0.2 for factual, 0.8 for creative writing
- `max_gen_len`: Token limit for response (different from context window)

### Langchain Integration Pattern

Langchain provides abstraction layer simplifying multi-model orchestration:

```python
from langchain.llms import Bedrock
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate

# Initialize Bedrock LLM wrapper
llm = Bedrock(
    model_id='ai21.j2-mid-v1',
    client=bedrock_client,
    model_kwargs={'temperature': 0.9}
)

# Create prompt template with variables
prompt = PromptTemplate(
    input_variables=['language', 'user_text'],
    template='You are a chatbot. You are in {language}. {user_text}'
)

# Chain prompt + LLM for reusable pipeline
bedrock_chain = LLMChain(llm=llm, prompt=prompt)

# Execute with dynamic inputs
response = bedrock_chain({'language': 'Spanish', 'user_text': 'What is Python?'})
```

**Advantages over raw boto3**:
1. **Unified interface**: Same API pattern works across OpenAI, Bedrock, Vertex AI, local models
2. **Prompt templating**: Parameterized prompts with variable substitution avoid string concatenation errors
3. **Chain composition**: Sequential operations (retrieval → context injection → generation) via single execution
4. **Memory management**: Conversation history tracking for multi-turn dialogs
5. **Output parsing**: Structured extraction from LLM responses (JSON, lists, specific formats)

## 3. Practical Examples

### Example 1: Model Access Request and Regional Configuration

**Objective**: Enable Bedrock access for new AWS account and verify model availability.

```python
# Step 1: Navigate to Bedrock console (AWS Management Console)
# Search for "Bedrock" → Amazon Bedrock service
# Click "Get started" → "Request model access"

# Step 2: Select models to enable
# - Check all Titan models (instant approval)
# - Check Claude 3 models (typically 5-15 minute approval)
# - Check Llama 2 models (typically instant)
# Click "Request model access" → Wait for approval

# Step 3: Verify regional availability
import boto3

def check_bedrock_models(region='us-east-1'):
    """List available foundation models in specified region."""
    client = boto3.client('bedrock', region_name=region)
    
    try:
        response = client.list_foundation_models()
        
        print(f"Available models in {region}:")
        for model in response['modelSummaries']:
            print(f"  - {model['modelId']}: {model['modelName']}")
            print(f"    Provider: {model['providerName']}")
            print(f"    Modalities: {', '.join(model['inputModalities'])} → {', '.join(model['outputModalities'])}")
    except Exception as e:
        print(f"Error accessing Bedrock in {region}: {e}")

# Check multiple regions for model availability
for region in ['us-east-1', 'us-west-2', 'eu-west-1', 'ap-south-1']:
    check_bedrock_models(region)
    print()
```

**Output interpretation**:
- us-east-1 typically has 15+ models including all Claude variants
- us-west-2 has similar coverage with potentially lower latency for West Coast users
- eu-west-1 required for GDPR compliance (data residency)
- ap-south-1 (Mumbai) may have limited model catalog—always verify before deployment

**Access request troubleshooting**:
- "Model access denied" after request: Check email for approval notification (can take 30 minutes)
- "Model not available in region": Switch to us-east-1 or us-west-2 for broadest support
- "Quota exceeded": Contact AWS support to increase service quotas (default: 1000 requests/minute)

### Example 2: IAM User Setup with Bedrock Permissions

**Objective**: Create least-privilege IAM user for Bedrock application access.

```bash
# Step 1: Create IAM user via AWS CLI (or use Console)
aws iam create-user --user-name bedrock-app-user

# Step 2: Create custom policy (more restrictive than AmazonBedrockFullAccess)
cat > bedrock-inference-policy.json <<EOF
{
    "Version": "2012-10-17",
    "Statement": [
        {
            "Effect": "Allow",
            "Action": [
                "bedrock:InvokeModel",
                "bedrock:InvokeModelWithResponseStream"
            ],
            "Resource": [
                "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-sonnet*",
                "arn:aws:bedrock:us-east-1::foundation-model/amazon.titan-text-express-v1"
            ]
        },
        {
            "Effect": "Allow",
            "Action": [
                "bedrock:ListFoundationModels"
            ],
            "Resource": "*"
        }
    ]
}
EOF

aws iam create-policy --policy-name BedrockInferenceOnlyPolicy \
    --policy-document file://bedrock-inference-policy.json

# Step 3: Attach policy to user
aws iam attach-user-policy --user-name bedrock-app-user \
    --policy-arn arn:aws:iam::YOUR_ACCOUNT_ID:policy/BedrockInferenceOnlyPolicy

# Step 4: Create access keys
aws iam create-access-key --user-name bedrock-app-user > access-key.json

# Step 5: Configure credentials locally
aws configure --profile bedrock-app
# Enter Access Key ID from access-key.json
# Enter Secret Access Key from access-key.json
# Enter region: us-east-1
# Enter output format: json
```

**Python code using specific profile**:

```python
import boto3

# Use named profile instead of default credentials
session = boto3.Session(profile_name='bedrock-app')
bedrock_client = session.client('bedrock-runtime', region_name='us-east-1')

# Verify credentials work
try:
    response = bedrock_client.invoke_model(
        modelId='amazon.titan-text-express-v1',
        body='{"inputText": "Hello", "textGenerationConfig": {"maxTokenCount": 50}}'
    )
    print("Authentication successful!")
except Exception as e:
    print(f"Authentication failed: {e}")
```

**Security best practices**:
- Rotate access keys every 90 days (set reminder or use AWS Secrets Manager rotation)
- Never commit access keys to Git repositories (use `.env` files with `.gitignore`)
- Use IAM roles instead of access keys when running on EC2/ECS/Lambda
- Enable CloudTrail logging to audit all Bedrock API calls
- Restrict resource ARNs to specific models preventing unauthorized model usage

### Example 3: Streamlit Chatbot with Multi-Model Support

**Objective**: Build interactive UI allowing users to select different Bedrock models dynamically.

```python
# File: app.py
import streamlit as st
import boto3
import json
from langchain.llms import Bedrock
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate

# Initialize Bedrock client
@st.cache_resource
def get_bedrock_client():
    return boto3.client('bedrock-runtime', region_name='us-east-1')

bedrock_client = get_bedrock_client()

# Model configurations
MODELS = {
    'Claude 3 Sonnet': {
        'id': 'anthropic.claude-3-sonnet-20240229-v1:0',
        'temp': 0.7,
        'description': 'Best for complex reasoning and long contexts'
    },
    'Llama 2 13B Chat': {
        'id': 'meta.llama2-13b-chat-v1',
        'temp': 0.8,
        'description': 'Cost-effective for general conversations'
    },
    'Titan Text Express': {
        'id': 'amazon.titan-text-express-v1',
        'temp': 0.9,
        'description': 'Low-latency AWS-native model'
    }
}

# Streamlit UI
st.set_page_config(page_title='Bedrock Multi-Model Chat', page_icon='🤖')
st.title('🤖 AWS Bedrock Multi-Model Chatbot')

# Sidebar for configuration
with st.sidebar:
    st.header('Configuration')
    selected_model = st.selectbox(
        'Select Model',
        options=list(MODELS.keys()),
        help='Different models optimized for different tasks'
    )
    st.info(MODELS[selected_model]['description'])
    
    language = st.selectbox(
        'Response Language',
        options=['English', 'Spanish', 'French', 'German', 'Hindi'],
        help='Model will respond in selected language'
    )
    
    temperature = st.slider(
        'Temperature',
        min_value=0.0,
        max_value=1.0,
        value=MODELS[selected_model]['temp'],
        step=0.1,
        help='Higher = more creative, Lower = more focused'
    )

# Initialize session state for conversation history
if 'messages' not in st.session_state:
    st.session_state.messages = []

# Display conversation history
for message in st.session_state.messages:
    with st.chat_message(message['role']):
        st.markdown(message['content'])

# Chat input
if prompt := st.chat_input('Ask me anything...'):
    # Add user message to history
    st.session_state.messages.append({'role': 'user', 'content': prompt})
    
    with st.chat_message('user'):
        st.markdown(prompt)
    
    # Generate response
    with st.chat_message('assistant'):
        with st.spinner('Thinking...'):
            try:
                # Create LLM with selected model
                llm = Bedrock(
                    model_id=MODELS[selected_model]['id'],
                    client=bedrock_client,
                    model_kwargs={'temperature': temperature}
                )
                
                # Create prompt template
                template = PromptTemplate(
                    input_variables=['language', 'user_input'],
                    template='You are a helpful assistant. Respond in {language}. User: {user_input}\nAssistant:'
                )
                
                # Execute chain
                chain = LLMChain(llm=llm, prompt=template)
                response = chain.run(language=language, user_input=prompt)
                
                # Display and save response
                st.markdown(response)
                st.session_state.messages.append({'role': 'assistant', 'content': response})
                
            except Exception as e:
                st.error(f'Error generating response: {str(e)}')
                st.info('Check AWS credentials and model access permissions')

# Clear conversation button
if st.sidebar.button('Clear Conversation'):
    st.session_state.messages = []
    st.rerun()
```

**Run application**:
```bash
# Install dependencies
pip install streamlit boto3 langchain

# Set AWS credentials (if not using aws configure)
export AWS_ACCESS_KEY_ID="your-access-key"
export AWS_SECRET_ACCESS_KEY="your-secret-key"
export AWS_DEFAULT_REGION="us-east-1"

# Launch Streamlit
streamlit run app.py
```

**Key features**:
- **Dynamic model switching**: Users select model without code changes
- **Session persistence**: Conversation history maintained via `st.session_state`
- **Error handling**: Graceful failures with actionable messages
- **Configuration flexibility**: Temperature and language controls
- **Caching**: `@st.cache_resource` prevents recreating boto3 client on every interaction

### Example 4: Cost Tracking and Monitoring

**Objective**: Implement token counting and cost estimation for Bedrock usage.

```python
import boto3
import json
from datetime import datetime, timedelta

class BedrockCostTracker:
    """Track and estimate AWS Bedrock usage costs."""
    
    # Pricing per 1K tokens (as of Dec 2024)
    PRICING = {
        'anthropic.claude-3-opus': {'input': 0.015, 'output': 0.075},
        'anthropic.claude-3-sonnet': {'input': 0.003, 'output': 0.015},
        'anthropic.claude-3-haiku': {'input': 0.00025, 'output': 0.00125},
        'meta.llama2-13b-chat-v1': {'input': 0.00075, 'output': 0.001},
        'meta.llama2-70b-chat-v1': {'input': 0.00195, 'output': 0.00256},
        'amazon.titan-text-express-v1': {'input': 0.0002, 'output': 0.0006},
        'amazon.titan-text-lite-v1': {'input': 0.00015, 'output': 0.0002},
    }
    
    def __init__(self, region='us-east-1'):
        self.client = boto3.client('bedrock-runtime', region_name=region)
        self.usage_log = []
    
    def estimate_tokens(self, text):
        """Rough estimation: 1 token ≈ 4 characters."""
        return len(text) // 4
    
    def invoke_with_tracking(self, model_id, prompt, max_tokens=512, temperature=0.7):
        """Invoke model and track cost."""
        input_tokens = self.estimate_tokens(prompt)
        
        # Invoke model
        response = self.client.invoke_model(
            modelId=model_id,
            body=json.dumps({
                'prompt': prompt,
                'max_gen_len': max_tokens,
                'temperature': temperature
            })
        )
        
        result = json.loads(response['body'].read())
        output_text = result.get('generation', '')
        output_tokens = self.estimate_tokens(output_text)
        
        # Calculate cost
        pricing = self.PRICING.get(model_id, {'input': 0, 'output': 0})
        input_cost = (input_tokens / 1000) * pricing['input']
        output_cost = (output_tokens / 1000) * pricing['output']
        total_cost = input_cost + output_cost
        
        # Log usage
        self.usage_log.append({
            'timestamp': datetime.now().isoformat(),
            'model_id': model_id,
            'input_tokens': input_tokens,
            'output_tokens': output_tokens,
            'cost_usd': total_cost
        })
        
        return output_text, total_cost
    
    def get_usage_summary(self, hours=24):
        """Summarize usage over time period."""
        cutoff = datetime.now() - timedelta(hours=hours)
        recent_usage = [
            log for log in self.usage_log
            if datetime.fromisoformat(log['timestamp']) > cutoff
        ]
        
        total_cost = sum(log['cost_usd'] for log in recent_usage)
        total_requests = len(recent_usage)
        total_input_tokens = sum(log['input_tokens'] for log in recent_usage)
        total_output_tokens = sum(log['output_tokens'] for log in recent_usage)
        
        return {
            'period_hours': hours,
            'total_requests': total_requests,
            'total_input_tokens': total_input_tokens,
            'total_output_tokens': total_output_tokens,
            'total_cost_usd': round(total_cost, 4),
            'avg_cost_per_request': round(total_cost / max(total_requests, 1), 4)
        }

# Usage example
tracker = BedrockCostTracker()

# Make tracked API calls
response1, cost1 = tracker.invoke_with_tracking(
    model_id='meta.llama2-13b-chat-v1',
    prompt='Explain machine learning in simple terms',
    max_tokens=200
)
print(f"Response: {response1}")
print(f"Cost: ${cost1:.6f}")

# Get usage summary
summary = tracker.get_usage_summary(hours=1)
print(f"\nUsage Summary (last 1 hour):")
print(f"  Requests: {summary['total_requests']}")
print(f"  Input tokens: {summary['total_input_tokens']:,}")
print(f"  Output tokens: {summary['total_output_tokens']:,}")
print(f"  Total cost: ${summary['total_cost_usd']}")
print(f"  Avg per request: ${summary['avg_cost_per_request']}")
```

**CloudWatch integration for production tracking**:

```python
import boto3

cloudwatch = boto3.client('cloudwatch')

def log_bedrock_metrics(model_id, tokens_in, tokens_out, latency_ms, cost_usd):
    """Send custom metrics to CloudWatch."""
    cloudwatch.put_metric_data(
        Namespace='BedrockUsage',
        MetricData=[
            {
                'MetricName': 'InputTokens',
                'Value': tokens_in,
                'Unit': 'Count',
                'Dimensions': [{'Name': 'ModelId', 'Value': model_id}]
            },
            {
                'MetricName': 'OutputTokens',
                'Value': tokens_out,
                'Unit': 'Count',
                'Dimensions': [{'Name': 'ModelId', 'Value': model_id}]
            },
            {
                'MetricName': 'Latency',
                'Value': latency_ms,
                'Unit': 'Milliseconds',
                'Dimensions': [{'Name': 'ModelId', 'Value': model_id}]
            },
            {
                'MetricName': 'Cost',
                'Value': cost_usd,
                'Unit': 'None',
                'Dimensions': [{'Name': 'ModelId', 'Value': model_id}]
            }
        ]
    )
```

### Example 5: RAG Application with Bedrock and FAISS

**Objective**: Build retrieval-augmented generation system using Bedrock for embeddings and generation.

```python
import boto3
import json
import faiss
import numpy as np
from PyPDF2 import PdfReader

class BedrockRAG:
    """RAG system using Bedrock Titan Embeddings and Claude."""
    
    def __init__(self):
        self.client = boto3.client('bedrock-runtime', region_name='us-east-1')
        self.embedding_model = 'amazon.titan-embed-text-v1'
        self.generation_model = 'anthropic.claude-3-sonnet-20240229-v1:0'
        self.index = None
        self.documents = []
    
    def get_embedding(self, text):
        """Generate embedding using Titan Embeddings."""
        response = self.client.invoke_model(
            modelId=self.embedding_model,
            body=json.dumps({'inputText': text})
        )
        result = json.loads(response['body'].read())
        return np.array(result['embedding'], dtype=np.float32)
    
    def load_documents_from_pdf(self, pdf_path, chunk_size=1000):
        """Extract and chunk text from PDF."""
        reader = PdfReader(pdf_path)
        text = ''.join(page.extract_text() for page in reader.pages)
        
        # Simple chunking by character count
        chunks = [
            text[i:i+chunk_size]
            for i in range(0, len(text), chunk_size)
        ]
        
        print(f"Extracted {len(chunks)} chunks from PDF")
        return chunks
    
    def build_index(self, documents):
        """Create FAISS index from document embeddings."""
        self.documents = documents
        embeddings = []
        
        print("Generating embeddings...")
        for i, doc in enumerate(documents):
            if i % 10 == 0:
                print(f"  Processing {i}/{len(documents)}")
            embedding = self.get_embedding(doc)
            embeddings.append(embedding)
        
        # Create FAISS index (L2 distance)
        embeddings_matrix = np.vstack(embeddings)
        dimension = embeddings_matrix.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings_matrix)
        
        print(f"Index built with {self.index.ntotal} vectors")
    
    def retrieve(self, query, top_k=3):
        """Retrieve most relevant documents."""
        query_embedding = self.get_embedding(query).reshape(1, -1)
        distances, indices = self.index.search(query_embedding, top_k)
        
        results = []
        for idx, distance in zip(indices[0], distances[0]):
            results.append({
                'document': self.documents[idx],
                'distance': float(distance)
            })
        return results
    
    def generate_answer(self, query, context_docs):
        """Generate answer using Claude with retrieved context."""
        context = '\n\n'.join(doc['document'] for doc in context_docs)
        
        prompt = f"""Human: Use the following context to answer the question. If the answer is not in the context, say "I don't have enough information."

Context:
{context}

Question: {query}


Assistant Human: {response}

```

**Usage example**:
```python
# Initialize RAG system
rag = BedrockRAG()

# Load and index PDF documents
documents = rag.load_documents_from_pdf('aws_whitepaper.pdf', chunk_size=1000)
rag.build_index(documents)

# Query the system
query = "What are the benefits of AWS Bedrock?"
results = rag.query(query, top_k=3)

print(f"Question: {query}")
print(f"\nAnswer: {results['answer']}")
print(f"\nSources:")
for i, source in enumerate(results['sources']):
    print(f"  {i+1}. Distance: {source['distance']:.4f}")
    print(f"     {source['document'][:100]}...")
```

## 4. Trade-offs & Pitfalls

### Pitfall 1: Model Access Request Delays

**Problem**: First-time Bedrock users encounter "AccessDeniedException" when invoking models without requesting access first, causing deployment blockers.

**Symptom**:
```python
# Error message
botocore.errorfactory.AccessDeniedException: An error occurred (AccessDeniedException) when calling the InvokeModel operation: Your account is not authorized to invoke this model.
```

**Solution**:
1. Navigate to Bedrock console → Model access
2. Request access for all needed models (approval: instant for Titan, 5-30 minutes for third-party)
3. Verify approval status before deploying code
4. Implement graceful error handling for access-denied scenarios

**Prevention Pattern**:
```python
def check_model_access(client, model_id):
    """Verify model access before invocation."""
    try:
        # Test with minimal prompt
        client.invoke_model(
            modelId=model_id,
            body=json.dumps({'inputText': 'test', 'textGenerationConfig': {'maxTokenCount': 1}})
        )
        return True
    except client.exceptions.AccessDeniedException:
        print(f"Model {model_id} not accessible. Request access in Bedrock console.")
        return False
```

**Trade-off Analysis**: Self-hosted models (no access approval) vs. Bedrock (approval required but zero infrastructure).

### Pitfall 2: Regional Model Availability Gaps

**Problem**: Deploying application in ap-southeast-2 (Sydney) but Claude 3 only available in us-east-1, causing cross-region latency (200-300ms overhead).

**Root Cause**: Model catalog varies by region—us-east-1/us-west-2 have 15+ models, other regions have 5-10 models.

**Solution**:
1. **Verify availability**: Check model catalog in target region before deployment
2. **Cross-region strategy**: Deploy application in ap-southeast-2, but Bedrock client points to us-east-1
3. **VPC endpoint optimization**: Use AWS PrivateLink for secure cross-region communication
4. **Latency monitoring**: Track p50/p95/p99 latencies, set alerts for degradation

**Code Example**:
```python
# Multi-region fallback pattern
REGIONS = ['us-east-1', 'us-west-2', 'eu-west-1']

def get_bedrock_client_with_fallback(preferred_region, model_id):
    """Try preferred region, fall back to others if model unavailable."""
    for region in [preferred_region] + [r for r in REGIONS if r != preferred_region]:
        client = boto3.client('bedrock-runtime', region_name=region)
        if check_model_access(client, model_id):
            print(f"Using {model_id} in {region}")
            return client, region
    raise Exception(f"Model {model_id} not available in any region")
```

**Trade-off Matrix**:
| Approach | Latency | Cost | Complexity |
|----------|---------|------|------------|
| Single region (model available) | Low (10-50ms) | Baseline | Low |
| Cross-region access | High (200-300ms) | +Data transfer costs | Medium |
| Multi-region deployment | Low | +Compute in multiple regions | High |

### Pitfall 3: Model-Specific Body Schemas

**Problem**: Switching from Titan to Claude causes "ValidationException" because each model family requires different JSON body structure.

**Examples of Schema Differences**:
```python
# Titan Text schema
titan_body = {
    'inputText': 'Hello world',
    'textGenerationConfig': {
        'maxTokenCount': 512,
        'temperature': 0.7,
        'topP': 0.9
    }
}

# Claude 3 schema (completely different)
claude_body = {
    'anthropic_version': 'bedrock-2023-05-31',
    'max_tokens': 512,
    'messages': [
        {'role': 'user', 'content': 'Hello world'}
    ],
    'temperature': 0.7
}

# Llama 2 schema (yet another format)
llama_body = {
    'prompt': 'Hello world',
    'max_gen_len': 512,
    'temperature': 0.7
}
```

**Solution**: Create model-agnostic wrapper abstracting schema differences.

```python
class BedrockModelAdapter:
    """Unified interface for different Bedrock models."""
    
    @staticmethod
    def prepare_body(model_id, prompt, max_tokens=512, temperature=0.7):
        """Convert generic parameters to model-specific schema."""
        if 'titan' in model_id:
            return json.dumps({
                'inputText': prompt,
                'textGenerationConfig': {
                    'maxTokenCount': max_tokens,
                    'temperature': temperature
                }
            })
        elif 'claude' in model_id:
            return json.dumps({
                'anthropic_version': 'bedrock-2023-05-31',
                'max_tokens': max_tokens,
                'messages': [{'role': 'user', 'content': prompt}],
                'temperature': temperature
            })
        elif 'llama' in model_id:
            return json.dumps({
                'prompt': prompt,
                'max_gen_len': max_tokens,
                'temperature': temperature
            })
        else:
            raise ValueError(f"Unknown model family: {model_id}")
    
    @staticmethod
    def parse_response(model_id, response_body):
        """Extract text from model-specific response format."""
        result = json.loads(response_body.read())
        
        if 'titan' in model_id:
            return result['results'][0]['outputText']
        elif 'claude' in model_id:
            return result['content'][0]['text']
        elif 'llama' in model_id:
            return result['generation']
        else:
            raise ValueError(f"Unknown model family: {model_id}")
```

### Pitfall 4: Missing Credential Configuration

**Problem**: Code works locally (using `aws configure`) but fails in Docker/CI environment with "NoCredentialsError".

**Root Cause**: boto3 credential discovery chain: (1) Explicit credentials in code → (2) Environment variables → (3) ~/.aws/credentials → (4) IAM role (EC2/ECS only). Docker containers lack (3) and (4).

**Solution Hierarchy**:
```python
# Priority 1: IAM roles (production - highest security)
# No code changes needed on EC2/ECS with attached role

# Priority 2: Environment variables (CI/CD, containers)
import os
client = boto3.client(
    'bedrock-runtime',
    region_name=os.environ['AWS_REGION'],
    aws_access_key_id=os.environ['AWS_ACCESS_KEY_ID'],
    aws_secret_access_key=os.environ['AWS_SECRET_ACCESS_KEY']
)

# Priority 3: AWS Secrets Manager (applications)
import boto3
secrets_client = boto3.client('secretsmanager')
secret = json.loads(secrets_client.get_secret_value(SecretId='bedrock-creds')['SecretString'])

client = boto3.client(
    'bedrock-runtime',
    region_name='us-east-1',
    aws_access_key_id=secret['access_key'],
    aws_secret_access_key=secret['secret_key']
)

# Priority 4: Explicit credentials (local dev only - never commit)
# Use .env files with python-dotenv, add .env to .gitignore
```

**Dockerfile Example**:
```dockerfile
FROM python:3.10-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# Credentials passed at runtime via -e flags
CMD ["python", "app.py"]
```

```bash
# Run container with credentials
docker run \
  -e AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE \
  -e AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY \
  -e AWS_REGION=us-east-1 \
  bedrock-app:latest
```

### Pitfall 5: Uncontrolled Token Costs

**Problem**: Production chatbot generates unexpectedly high bills ($500-2000/month) due to verbose responses and lack of token limits.

**Cost Breakdown Example**:
```
Claude 3 Sonnet: $0.003 input, $0.015 output per 1K tokens
Daily usage: 100K requests × 200 tokens avg input × 800 tokens avg output

Cost calculation:
Input: 100,000 × (200/1000) × $0.003 = $60/day
Output: 100,000 × (800/1000) × $0.015 = $1,200/day
Monthly: ($60 + $1,200) × 30 = $37,800/month
```

**Solution Strategy**:
1. **Token limiting**: Set aggressive `max_tokens` (100-300 for chatbots, 50-100 for classification)
2. **Prompt optimization**: Reduce system prompts from 500 tokens to 100 tokens
3. **Model downgrading**: Use Haiku ($0.00025/$0.00125) for simple tasks instead of Sonnet
4. **Caching**: Cache frequent queries (75% hit rate = 75% cost reduction)
5. **Rate limiting**: Prevent abuse with per-user quotas

```python
import hashlib
from functools import lru_cache

class CachedBedrockClient:
    """LRU cache wrapper for Bedrock responses."""
    
    def __init__(self, client, cache_size=1000):
        self.client = client
        self.cache_size = cache_size
    
    def _cache_key(self, model_id, prompt):
        """Generate cache key from model and prompt."""
        return hashlib.md5(f"{model_id}:{prompt}".encode()).hexdigest()
    
    @lru_cache(maxsize=1000)
    def invoke_cached(self, model_id, prompt, max_tokens=200):
        """Invoke with caching for identical prompts."""
        cache_key = self._cache_key(model_id, prompt)
        
        # Check cache (in production, use Redis/Memcached)
        # For demo, using functools.lru_cache
        
        return self.client.invoke_model(
            modelId=model_id,
            body=json.dumps({
                'prompt': prompt,
                'max_gen_len': max_tokens
            })
        )
```

**Cost Optimization Decision Matrix**:
| Optimization | Savings | Implementation Effort | User Impact |
|--------------|---------|----------------------|-------------|
| Token limits (max_tokens=150) | 40-60% | 5 minutes | Low (if well-tuned) |
| Model downgrade (Sonnet→Haiku) | 90% | 10 minutes | Medium (quality loss) |
| Prompt compression | 20-30% | 2-4 hours | None |
| Response caching | 50-80% | 4-8 hours | None |
| Rate limiting | 30-50% | 2-4 hours | High (blocks legitimate users if misconfigured) |

### Pitfall 6: Inadequate Error Handling for Throttling

**Problem**: Application crashes during traffic spikes with "ThrottlingException: Rate exceeded" because Bedrock has default quotas (100-1000 requests/minute depending on model).

**Symptom**:
```
botocore.errorfactory.ThrottlingException: An error occurred (ThrottlingException) when calling the InvokeModel operation (reached max retries: 4): Rate exceeded
```

**Solution**: Implement exponential backoff with jitter and quota monitoring.

```python
import time
import random

def invoke_with_retry(client, model_id, body, max_retries=5):
    """Invoke Bedrock with exponential backoff."""
    for attempt in range(max_retries):
        try:
            response = client.invoke_model(modelId=model_id, body=body)
            return response
        
        except client.exceptions.ThrottlingException as e:
            if attempt == max_retries - 1:
                raise  # Final attempt failed
            
            # Exponential backoff: 2^attempt seconds + jitter
            wait_time = (2 ** attempt) + random.uniform(0, 1)
            print(f"Rate limited, retrying in {wait_time:.2f}s (attempt {attempt+1}/{max_retries})")
            time.sleep(wait_time)
        
        except client.exceptions.ServiceUnavailableException as e:
            # AWS service issue, immediate retry with shorter backoff
            if attempt == max_retries - 1:
                raise
            time.sleep(1)
        
        except client.exceptions.ModelTimeoutException as e:
            # Model took too long, retry with same request
            if attempt == max_retries - 1:
                raise
            time.sleep(0.5)
```

**Quota Increase Request**:
```python
# Monitor usage to determine quota needs
import boto3

cloudwatch = boto3.client('cloudwatch')

def get_usage_metrics(hours=24):
    """Check Bedrock invocation metrics."""
    response = cloudwatch.get_metric_statistics(
        Namespace='AWS/Bedrock',
        MetricName='Invocations',
        Dimensions=[{'Name': 'ModelId', 'Value': 'anthropic.claude-3-sonnet-20240229-v1:0'}],
        StartTime=datetime.now() - timedelta(hours=hours),
        EndTime=datetime.now(),
        Period=3600,  # 1-hour granularity
        Statistics=['Sum', 'Average']
    )
    
    total_invocations = sum(p['Sum'] for p in response['Datapoints'])
    peak_hour = max(p['Sum'] for p in response['Datapoints'])
    
    print(f"Total invocations (24h): {total_invocations:,}")
    print(f"Peak hour: {peak_hour:,} requests")
    print(f"Recommended quota: {peak_hour * 1.5:,} requests/hour")
```

## 5. Mental Models

### Model 1: Bedrock as Model Supermarket

**Analogy**: AWS Bedrock functions like a supermarket for foundation models—walk in, choose from multiple brands (Anthropic, Meta, Amazon), pay only for what you consume (per-token pricing), no need to own storage infrastructure (refrigerators/warehouses).

**Traditional Self-Hosting (Grocery Farming)**:
- Grow your own crops (train from scratch): 6-12 months, $1M+ compute
- Buy wholesale (download pre-trained models): 138GB download, GPU requirements
- Build storage (provision infrastructure): EC2 instances, load balancers, monitoring
- Inventory management (model versioning): Track weights, handle updates manually

**Bedrock (Supermarket Shopping)**:
- Browse catalog (15+ models): Instant availability, zero download
- Purchase on-demand (API access): Pay per token ($0.00015-0.075 per 1K tokens)
- Zero storage costs: AWS handles model hosting and scaling
- Automatic updates: New model versions deployed without user intervention

**Decision Framework**:
- **Bedrock**: Production apps needing 5-10 models, <100M tokens/month, fast iteration
- **Self-hosting**: Single specialized model, >1B tokens/month, air-gapped environments

### Model 2: IAM as Building Security Layers

**Analogy**: AWS IAM credentials work like a building's security system with multiple authentication layers—access key is your employee badge, IAM policies are floor permissions, model access requests are room-specific keycards.

**Security Layers**:
1. **Building Entrance (AWS Account)**: Access Key ID + Secret Key grants entry to AWS
2. **Floor Access (Service Permissions)**: IAM policy determines which floors (S3, Bedrock, EC2) you can access
3. **Room Keycards (Model Access)**: Additional approval required for specific rooms (Claude, Llama models)
4. **Elevator (Region Selection)**: Different floors (regions) have different room layouts (model availability)

**Example Security Perimeter**:
```python
# Layer 1: AWS account access (building entrance)
client = boto3.client(
    'bedrock-runtime',
    aws_access_key_id='AKIA...',      # Employee badge
    aws_secret_access_key='wJalrX...'  # Badge PIN
)

# Layer 2: Service permission (floor access)
# IAM policy must include: "bedrock:InvokeModel"

# Layer 3: Model access (room keycard)
# Must request access in Bedrock console per model family

# Layer 4: Regional availability (elevator)
# us-east-1 has more "rooms" than ap-south-1
```

**When to Use Which Layer**:
- **Least Privilege**: Create IAM users per application (separate badges), not shared root account
- **Role-Based**: EC2/ECS use IAM roles (building staff uniforms) instead of access keys
- **Temporary Access**: STS temporary credentials (visitor badges) for contractors/external tools

### Model 3: Token Costs as Utility Metering

**Analogy**: Bedrock's per-token pricing resembles electricity metering—you pay for exact consumption (kilowatt-hours = tokens), not flat monthly fees. Understanding usage patterns enables cost optimization like home energy efficiency.

**Electricity Consumption Equivalents**:
- **Input tokens** = Water intake: You pay for water supply (prompts sent to model)
- **Output tokens** = Electricity usage: Higher cost for power consumed (model's generated responses)
- **Temperature parameter** = Air conditioning setting: Higher values use more "energy" (creativity/randomness)
- **max_tokens** = Circuit breaker: Prevents runaway consumption

**Cost Monitoring Dashboard (Like Utility Bill)**:
```python
class TokenMeter:
    """Track token usage like electricity meter."""
    
    def __init__(self):
        self.hourly_usage = defaultdict(lambda: {'input': 0, 'output': 0, 'cost': 0})
    
    def record_usage(self, timestamp, input_tokens, output_tokens, model_cost_per_1k):
        """Log consumption per hour."""
        hour_key = timestamp.strftime('%Y-%m-%d %H:00')
        
        self.hourly_usage[hour_key]['input'] += input_tokens
        self.hourly_usage[hour_key]['output'] += output_tokens
        
        cost = (input_tokens / 1000) * model_cost_per_1k['input'] + \
               (output_tokens / 1000) * model_cost_per_1k['output']
        self.hourly_usage[hour_key]['cost'] += cost
    
    def get_peak_hours(self):
        """Identify high-consumption periods (like peak electricity hours)."""
        return sorted(
            self.hourly_usage.items(),
            key=lambda x: x[1]['cost'],
            reverse=True
        )[:5]
```

**Optimization Strategies (Energy Efficiency)**:
- **LED bulbs** → Model downgrade: Haiku uses 90% less "energy" than Opus for same task
- **Smart thermostat** → Dynamic temperature: Lower creativity (0.2) for factual tasks
- **Insulation** → Prompt compression: Remove unnecessary context words
- **Solar panels** → Caching: Reuse previous responses for identical queries

### Model 4: Multi-Model Orchestration as Orchestra

**Analogy**: Using multiple Bedrock models resembles conducting an orchestra—assign specialized instruments (models) to appropriate parts (tasks), coordinate timing (API calls), blend outputs harmoniously.

**Orchestra Sections = Model Families**:
- **Strings (Claude)**: Complex melodies requiring nuance—legal contracts, code generation, multi-step reasoning
- **Brass (Llama)**: Powerful volume at lower cost—content moderation, classification, summarization
- **Woodwinds (Titan)**: Quick passages with low latency—chatbot responses, real-time translation
- **Percussion (Embeddings)**: Rhythm section maintaining structure—semantic search, clustering, recommendations

**Conductor's Score (Orchestration Logic)**:
```python
class ModelOrchestrator:
    """Route tasks to optimal models like conductor assigns instruments."""
    
    def __init__(self):
        self.claude = boto3.client('bedrock-runtime', region_name='us-east-1')
        self.task_routing = {
            'reasoning': 'anthropic.claude-3-sonnet-20240229-v1:0',  # Strings
            'classification': 'meta.llama2-13b-chat-v1',              # Brass
            'chat': 'amazon.titan-text-express-v1',                    # Woodwinds
            'embeddings': 'amazon.titan-embed-text-v1'                 # Percussion
        }
    
    def route_task(self, task_type, content):
        """Assign task to appropriate model."""
        model_id = self.task_routing.get(task_type)
        
        if task_type == 'reasoning':
            # Complex task → Premium model (slower, expensive, high quality)
            return self._invoke_claude(content, max_tokens=1000)
        
        elif task_type == 'classification':
            # Simple task → Cost-effective model (fast, cheap, adequate quality)
            return self._invoke_llama(content, max_tokens=50)
        
        elif task_type == 'chat':
            # Low-latency task → Fast model (very fast, very cheap, good enough)
            return self._invoke_titan(content, max_tokens=150)
        
        elif task_type == 'embeddings':
            # Support task → Specialized model (task-specific)
            return self._get_embedding(content)
```

**Ensemble Performance (Orchestrated Harmony)**:
```python
def analyze_legal_document(document):
    """Multi-model workflow for comprehensive analysis."""
    orchestrator = ModelOrchestrator()
    
    # Step 1: Classification (Brass - fast triage)
    doc_type = orchestrator.route_task('classification', 
        f"Classify this document type: {document[:500]}")
    
    # Step 2: Embedding (Percussion - structural support)
    chunks = chunk_document(document)
    embeddings = [orchestrator.route_task('embeddings', chunk) for chunk in chunks]
    
    # Step 3: Deep analysis (Strings - complex melody)
    insights = orchestrator.route_task('reasoning',
        f"Analyze legal risks in this {doc_type}: {document}")
    
    # Step 4: Summary (Woodwinds - quick conclusion)
    summary = orchestrator.route_task('chat',
        f"Summarize in 3 sentences: {insights}")
    
    return {
        'type': doc_type,
        'embeddings': embeddings,
        'analysis': insights,
        'summary': summary
    }
```

### Model 5: Bedrock vs. Vertex AI vs. Azure OpenAI as Transportation Modes

**Analogy**: Choosing LLMOps platforms resembles selecting transportation—each has optimal use cases based on distance (project scope), cargo (model requirements), and existing infrastructure (cloud ecosystem).

**AWS Bedrock (Cargo Ship)**:
- **Capacity**: 15+ models from 6 providers (large carrying capacity)
- **Speed**: Moderate latency (200-500ms typical)
- **Cost**: Per-token pricing competitive for high volume
- **Routes**: Best if already in AWS ecosystem (S3, Lambda, DynamoDB integration)
- **Restrictions**: Regional availability varies (some ports lack certain models)

**Google Vertex AI (High-Speed Train)**:
- **Capacity**: Gemini models + PaLM family (focused selection)
- **Speed**: Low latency (100-300ms) with Google infrastructure
- **Cost**: Higher per-token but includes Model Garden infrastructure
- **Routes**: Best if using BigQuery, Cloud Storage, Vertex AI Pipelines
- **Restrictions**: No Claude models, limited third-party options

**Azure OpenAI Service (Private Jet)**:
- **Capacity**: OpenAI models only (GPT-4, GPT-3.5, DALL-E)
- **Speed**: Very low latency (50-200ms) with Azure backbone
- **Cost**: Premium pricing, requires quota approval
- **Routes**: Best if using Azure enterprise services (AD, Cosmos DB)
- **Restrictions**: Quota limits strictly enforced, limited model diversity

**Decision Matrix**:
| Criterion | AWS Bedrock | Google Vertex AI | Azure OpenAI |
|-----------|-------------|------------------|--------------|
| Model diversity | ⭐⭐⭐⭐⭐ (15+ models) | ⭐⭐⭐ (Gemini focus) | ⭐⭐ (OpenAI only) |
| AWS integration | ⭐⭐⭐⭐⭐ | ⭐ | ⭐ |
| Enterprise features | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| Cost efficiency | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐ |
| Getting started | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐ (quota approval) |

**When to Switch Transportation Modes**:
- Already on AWS + need Claude? → Bedrock (cargo ship at familiar port)
- Need Gemini's multimodal capabilities? → Vertex AI (train with specialized cars)
- Enterprise with Azure EA contracts? → Azure OpenAI (pre-paid jet service)
- Multi-cloud strategy? → Use all three with abstraction layer (intermodal shipping)

## 6. Key Takeaways

### Platform Architecture & Access

1. **Bedrock Positioning**: Managed service providing API access to 15+ foundation models from Anthropic (Claude), Meta (Llama), AI21 (Jurassic), Amazon (Titan), Stability AI, and Cohere without infrastructure management.

2. **Authentication Flow**: IAM user creation → AmazonBedrockFullAccess policy attachment → Access key generation → AWS CLI configuration (`aws configure`) → Model access requests per family (5-30 minute approval).

3. **Regional Availability**: us-east-1 and us-west-2 offer broadest model catalog (15+ models); other regions may have limited selection (5-10 models)—always verify before deployment.

4. **Control vs. Data Plane**: Control plane handles model catalog and management; data plane serves inference requests; separate for security and scalability.

5. **Private Connectivity**: AWS PrivateLink and VPC endpoints enable secure Bedrock access without internet exposure for regulated industries (HIPAA, PCI-DSS).

6. **Access Tiers**: Public preview models (experimental) → General availability (production-ready) → Custom models (fine-tuned)—each has different SLA guarantees.

7. **Quota Limits**: Default 100-1000 requests/minute per model; contact AWS Support for increases based on CloudWatch metrics demonstrating sustained usage.

8. **Model Updates**: AWS deploys new model versions automatically (e.g., claude-3-sonnet-20240229-v1:0 → v1:1); version pinning available via model ID for stability.

9. **Compliance Certifications**: Bedrock inherits AWS certifications (SOC 2, ISO 27001, HIPAA eligible) making it suitable for enterprise deployments without separate audits.

10. **Cross-Region Latency**: Accessing us-east-1 models from ap-south-1 adds 200-300ms round-trip; balance model availability vs. latency requirements.

### Model Selection & Capabilities

11. **Claude 3 Hierarchy**: Haiku ($0.00025/$0.00125 per 1K tokens) for speed, Sonnet ($0.003/$0.015) for balance, Opus ($0.015/$0.075) for maximum capability—10x price difference between tiers.

12. **Llama Economics**: 13B model ($0.00075/$0.001) offers 75% cost savings vs. Claude Sonnet with acceptable quality loss for simple tasks (classification, summarization).

13. **Titan Specialization**: Express model for general text, Lite for ultra-low-latency, Embeddings (768-dim) for semantic search—AWS-native with tightest S3/Lambda integration.

14. **Context Window Trade-offs**: Claude 200K tokens enables full document analysis; Llama 4K requires chunking strategies; longer contexts increase latency and cost.

15. **Multimodal Capabilities**: Claude 3 accepts images + text; Titan Image Generator creates images from text; Stable Diffusion XL for advanced image generation ($0.04 per image).

16. **Streaming Responses**: Use `InvokeModelWithResponseStream` for token-by-token generation reducing time-to-first-token from 2-5 seconds to 100-300ms for better UX.

17. **Model Warm-up**: First request to a model may take 3-5 seconds (cold start); subsequent requests <500ms; implement health checks to keep models warm.

18. **Fine-tuning Availability**: Claude and Titan support custom fine-tuning; Llama requires SageMaker; training data minimum 100 examples, typically 1000+ for quality.

19. **Embedding Dimensions**: Titan 768-dim ($0.0001/1K tokens) vs. Cohere 1024-dim—higher dimensions capture more nuance but increase vector DB storage costs (3KB vs. 4KB per vector).

20. **Model Deprecation**: AWS provides 6-12 month notice before model retirement; monitor `ListFoundationModels` API for deprecation warnings and migration paths.

### Implementation Patterns

21. **boto3 Client Pattern**: `boto3.client('bedrock-runtime', region_name='us-east-1')` for inference; `boto3.client('bedrock')` for management operations (list models, fine-tuning jobs).

22. **Body Schema Variations**: Titan uses `inputText` + `textGenerationConfig`, Claude uses `messages` array + `anthropic_version`, Llama uses `prompt`—requires model-specific adapters.

23. **Langchain Abstraction**: `Bedrock(model_id='...', client=bedrock_client)` provides unified interface across providers; simplifies switching models without rewriting application code.

24. **Prompt Template Pattern**: `PromptTemplate(input_variables=['lang', 'text'], template='...')` + `LLMChain` enables parameterized prompts reducing string concatenation bugs.

25. **Error Handling Hierarchy**: `AccessDeniedException` (model access), `ThrottlingException` (rate limits), `ValidationException` (body schema), `ServiceUnavailableException` (AWS outage)—implement specific handlers.

26. **Exponential Backoff**: `wait_time = 2^attempt + random.uniform(0,1)` for throttling retries; max 5 attempts; track failures in CloudWatch for quota increase requests.

27. **Cost Tracking Pattern**: Estimate tokens as `len(text) // 4`; multiply by model-specific pricing; log to CloudWatch custom metrics for real-time dashboards and alerts.

28. **Caching Strategy**: Hash model_id + prompt for cache key; use Redis/Memcached for distributed caching; 75% hit rate = 75% cost reduction for read-heavy workloads.

29. **RAG Architecture**: FAISS for local vector storage, Bedrock Titan Embeddings (768-dim) for vectors, Claude for generation—complete RAG stack without Pinecone/Weaviate subscriptions.

30. **Async Patterns**: For web apps, use `asyncio` with boto3's aiobotocore wrapper preventing request blocking; alternatively, queue tasks in SQS for background processing.

### Production Deployment

31. **Credential Hierarchy**: IAM roles (production EC2/ECS) > Environment variables (containers/CI) > Secrets Manager (applications) > AWS CLI config (local dev) > Hard-coded keys (never).

32. **Multi-Model Routing**: Create model selector based on task complexity—Claude for reasoning (legal, code), Llama for classification (sentiment, categorization), Titan for chat (customer service).

33. **Token Limit Enforcement**: Set `max_tokens=100-300` for chatbots, `50-100` for classification, `500-1000` for document analysis—prevents runaway costs from verbose outputs.

34. **CloudWatch Integration**: Send custom metrics (InputTokens, OutputTokens, Latency, Cost) per model_id for per-model performance tracking and cost attribution.

35. **VPC Endpoint Configuration**: Deploy Bedrock VPC endpoint in private subnets for secure access from Lambda/ECS without NAT Gateway (reduces data transfer costs + improves security posture).

36. **Container Deployment**: Pass credentials via environment variables (`-e AWS_ACCESS_KEY_ID`), never bake into images; use multi-stage builds to minimize image size (<100MB).

37. **Rate Limit Headers**: Check response headers for `x-amzn-RateLimit-Limit` and `x-amzn-RateLimit-Remaining` to implement adaptive throttling before hitting quota.

38. **Model Selection UI**: Provide users model choice (Haiku/Sonnet/Opus) with cost display ($0.0005 vs. $0.015 per request) for cost-conscious power users.

39. **Logging Sensitive Data**: Bedrock requests may contain PII; configure CloudWatch Logs encryption at rest (KMS), set retention policies (7-30 days), implement log scrubbing.

40. **Disaster Recovery**: Multi-region deployment with us-east-1 primary, us-west-2 failover; health checks every 60 seconds; automatic failover on 3 consecutive failures; RTO <5 minutes for model API access.
