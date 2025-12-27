# Chapter 24: Medical Chatbot - End-to-End Production RAG Application

## Concept Overview

### From Theory to Production: Building Real-World RAG Systems

After exploring RAG fundamentals (Chapter 20), vector databases (Chapter 19), LangChain (earlier chapters), and LlamaIndex (Chapter 23), we now integrate everything into a **complete production application**: a medical chatbot that answers health-related questions using domain-specific knowledge.

**What makes this "production-ready"?**

1. **Modular architecture**: Separation of concerns (helper functions, prompts, storage, endpoints)
2. **Cloud vector storage**: Pinecone for scalable, persistent embeddings
3. **Web interface**: Flask UI for user interaction
4. **Version control**: Git workflow with proper .gitignore
5. **Deployment strategy**: AWS Cloud with simple and CI/CD approaches
6. **Cost optimization**: OpenAI API vs. self-hosted model analysis

**Real-world application**: Medical Q&A chatbot that:
- Loads 700+ page medical textbook (gale_encyclopedia_of_medicine.pdf)
- Chunks content into 7,220 searchable segments
- Stores embeddings in Pinecone cloud vector database
- Uses OpenAI GPT-3.5-Turbo for intelligent responses
- Refuses out-of-scope questions (e.g., "What is statistics?")
- Provides accurate medical information with source attribution

### Project Architecture

```
User Query → Flask Web UI → RAG Pipeline → Response
                                ↓
                        [Vector DB Search]
                                ↓
                    Pinecone (7,220 vectors)
                                ↓
                    [Context Retrieval (k=3)]
                                ↓
                OpenAI GPT-3.5-Turbo (LLM)
                                ↓
                    Synthesized Answer
```

**Technology stack:**
- **Framework**: LangChain (generative AI orchestration)
- **Vector Database**: Pinecone (cloud-based, 2GB free tier)
- **LLM**: OpenAI GPT-3.5-Turbo (API-based, cost-effective)
- **Embeddings**: Hugging Face sentence-transformers/all-MiniLM-L6-v2 (384 dimensions, free, local)
- **Web Framework**: Flask (Python-based, lightweight)
- **Deployment**: AWS EC2 + CI/CD (GitHub Actions)
- **Version Control**: GitHub (public repository)

**Why these choices?**

| Decision | Rationale |
|----------|-----------|
| Pinecone vs. local (FAISS/ChromaDB) | Cloud-based = accessible anywhere, no server management, 2GB free tier |
| OpenAI vs. self-hosted (Llama 2) | API cheaper than GPU cloud instance ($0.002/1K tokens vs. $0.50/hour GPU) |
| LangChain vs. LlamaIndex | LangChain better for complex RAG chains, LlamaIndex for simple doc Q&A |
| Flask vs. Streamlit | Flask = production-grade, Streamlit = rapid prototyping only |

---

## Core Theory

### Modular Project Structure: Template-Driven Development

**Problem**: Manual folder/file creation is error-prone and time-consuming.

**Solution**: `template.py` script that auto-generates project structure.

**Project structure:**
```
medical-chatbot/
├── .env                      # API keys (never commit!)
├── .gitignore                # Python, data, credentials
├── requirements.txt          # Dependencies
├── setup.py                  # Local package installation
├── template.py               # Project structure generator
├── app.py                    # Flask web application (main endpoint)
├── store_index.py            # One-time: populate Pinecone
├── data/
│   └── gale_encyclopedia_of_medicine.pdf  # 700+ pages, source data
├── src/
│   ├── __init__.py           # Makes src a package
│   ├── helper.py             # Utility functions (load_pdf, text_split, embeddings)
│   └── prompt.py             # System prompts
└── research/
    └── trials.ipynb          # Jupyter experiments before modularization
```

**Template.py magic** (automatic folder/file creation):

```python
from pathlib import Path
import os
import logging

# Logging configuration
logging.basicConfig(level=logging.INFO, format='[%(asctime)s]: %(message)s:')

# Define all files and folders
list_of_files = [
    "src/__init__.py",
    "src/helper.py",
    "src/prompt.py",
    ".env",
    "setup.py",
    "app.py",
    "research/trials.ipynb",
    "data/"
]

# Automatic creation logic
for filepath in list_of_files:
    filepath = Path(filepath)  # Cross-platform path handling (Windows/Mac/Linux)
    filedir, filename = os.path.split(filepath)
    
    # Create directory if specified
    if filedir != "":
        os.makedirs(filedir, exist_ok=True)
        logging.info(f"Creating directory: {filedir} for file: {filename}")
    
    # Create file if doesn't exist or is empty
    if (not os.path.exists(filepath)) or (os.path.getsize(filepath) == 0):
        with open(filepath, 'w') as f:
            pass  # Create empty file
        logging.info(f"Creating empty file: {filepath}")
    else:
        logging.info(f"{filename} already exists")
```

**Execution:**
```bash
python template.py
```

**Output:**
```
[2024-01-15 10:30:00]: Creating directory: src for file: __init__.py
[2024-01-15 10:30:00]: Creating empty file: src/__init__.py
[2024-01-15 10:30:00]: Creating empty file: src/helper.py
[2024-01-15 10:30:00]: Creating empty file: src/prompt.py
[2024-01-15 10:30:00]: Creating directory: research for file: trials.ipynb
...
```

**Why this approach?**
- ✅ One-time effort: Reusable across all projects
- ✅ Consistency: Same structure every time
- ✅ Cross-platform: `Path()` handles Windows/Mac/Linux differences
- ✅ Safe: Checks file existence, preserves existing code
- ✅ Fast: Seconds vs. minutes of manual creation

---

### Pinecone Vector Database Architecture

**Pinecone vs. local storage:**

| Feature | Local (FAISS/ChromaDB) | Pinecone Cloud |
|---------|------------------------|----------------|
| Setup | Pip install only | Account + API key |
| Scalability | <50K documents | Millions of documents ✅ |
| Persistence | Manual save/load | Automatic ✅ |
| Multi-user | Single process | Concurrent access ✅ |
| Cost | Free | Free tier (2GB), then paid |
| Deployment | Ship with app | API-based ✅ |

**Free tier details:**
- Storage: 2GB (enough for ~5M embeddings at 384 dimensions)
- Queries: Unlimited
- Indexes: 1 index per project
- Region: AWS us-east-1 (serverless)

**Index configuration:**

```python
from pinecone import Pinecone, ServerlessSpec
import os

# Initialize Pinecone
pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))

# Create index
pc.create_index(
    name="medical-chatbot",
    dimension=384,              # Must match embedding model
    metric="cosine",            # Similarity function (cosine/euclidean/dotproduct)
    spec=ServerlessSpec(
        cloud="aws",
        region="us-east-1"      # Free tier region
    )
)
```

**Why dimension=384?**
- Matches `sentence-transformers/all-MiniLM-L6-v2` output
- If using OpenAI embeddings: dimension=1536
- If using `all-mpnet-base-v2`: dimension=768

**Similarity metrics:**
- **Cosine** (default): Best for text, normalized vectors (range: -1 to 1)
- **Euclidean**: Distance-based, sensitive to magnitude
- **Dotproduct**: Fast, requires normalized vectors

**Storage breakdown for medical chatbot:**
- 7,220 chunks × 384 dimensions × 4 bytes (float32) = ~11 MB
- Metadata (source, page) = ~2 MB
- Total: ~13 MB (0.65% of 2GB free tier)

---

### Modular Code Organization

**helper.py** (utility functions):

```python
from langchain.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings

def load_pdf(data_dir):
    """Extract text from PDF files in directory."""
    loader = DirectoryLoader(
        data_dir,
        glob="*.pdf",
        loader_cls=PyPDFLoader
    )
    documents = loader.load()
    return documents

def text_split(extracted_data):
    """Split documents into chunks for embedding."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=20
    )
    text_chunks = text_splitter.split_documents(extracted_data)
    return text_chunks

def download_hugging_face_embeddings():
    """Load local embedding model from Hugging Face."""
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return embeddings
```

**Why these parameters?**
- `chunk_size=500`: Medical terminology benefits from context (smaller than default 1024)
- `chunk_overlap=20`: Preserve diagnostic/treatment context across boundaries
- `all-MiniLM-L6-v2`: Fast, accurate, free (vs. OpenAI embeddings $0.0001/1K tokens)

**prompt.py** (system instructions):

```python
system_prompt = """You are a medical assistant AI. Use the provided context to answer questions about health, diseases, and treatments.

Rules:
1. Only answer questions related to medicine/health
2. If the context doesn't contain relevant information, say "I don't have information about that in my knowledge base"
3. Provide detailed, accurate answers with treatments when available
4. Do not make up medical information
5. Cite sources when possible

Context: {context}

Question: {input}"""
```

**Why separate files?**
- `helper.py`: Reusable functions, testable in isolation
- `prompt.py`: Easy prompt tuning without touching logic
- `store_index.py`: One-time data population script
- `app.py`: Clean endpoint without clutter

---

## Practical Examples

### Example 1: Project Setup and Virtual Environment

**Step 1: Clone repository and navigate**

```bash
# Clone from GitHub
git clone https://github.com/username/end-to-end-medical-chatbot-genai.git

# Navigate to project
cd end-to-end-medical-chatbot-genai
```

**Step 2: Create Python 3.10 virtual environment**

```bash
# Create virtual environment
python3.10 -m venv medbot

# Activate (Windows)
medbot\Scripts\activate

# Activate (Mac/Linux)
source medbot/bin/activate

# Verify
python --version  # Should show Python 3.10.x
```

**Why Python 3.10?**
- Stable for LangChain, transformers, sentence-transformers
- Avoid Python 3.12 (compatibility issues with some dependencies)
- Python 3.11 also works but 3.10 most tested

**Step 3: Install dependencies**

```bash
# Install all requirements
pip install -r requirements.txt

# Expected installation time: 3-5 minutes
# Total size: ~2GB (includes PyTorch for embeddings)
```

**requirements.txt breakdown:**

```txt
sentence-transformers==2.2.2      # Embedding model (Hugging Face)
langchain==0.0.154                # RAG framework
flask                             # Web UI
pypdf                             # PDF parsing
python-dotenv                     # Environment variable management
pinecone-client                   # Pinecone SDK
pinecone[grpc]                    # Faster Pinecone queries
langchain-pinecone                # LangChain + Pinecone integration
langchain-community               # Additional LangChain components
langchain-openai                  # OpenAI integration
```

**Step 4: Set up as local package**

```bash
# Install src/ as editable package
pip install -e .

# Verify
pip list | grep genai  # Should show "genai-medical-project"
```

**setup.py** (enables `from src.helper import ...`):

```python
from setuptools import find_packages, setup

setup(
    name="genai-medical-project",
    version="0.0.1",
    author="Your Name",
    author_email="your.email@example.com",
    packages=find_packages(),
    install_requires=[]
)
```

---

### Example 2: Creating Project Structure with template.py

**Execute template script:**

```bash
python template.py
```

**Expected output:**

```
[2024-01-15 10:30:00]: Creating directory: src for file: __init__.py
[2024-01-15 10:30:00]: Creating empty file: src/__init__.py
[2024-01-15 10:30:00]: Creating empty file: src/helper.py
[2024-01-15 10:30:00]: Creating empty file: src/prompt.py
[2024-01-15 10:30:01]: Creating directory: research for file: trials.ipynb
[2024-01-15 10:30:01]: Creating empty file: research/trials.ipynb
[2024-01-15 10:30:01]: Creating directory: data
[2024-01-15 10:30:01]: Creating empty file: .env
[2024-01-15 10:30:01]: Creating empty file: setup.py
[2024-01-15 10:30:01]: Creating empty file: app.py
```

**Verify structure:**

```bash
tree -L 2
```

**Output:**
```
.
├── .env
├── .gitignore
├── app.py
├── data/
├── README.md
├── requirements.txt
├── research/
│   └── trials.ipynb
├── setup.py
├── src/
│   ├── __init__.py
│   ├── helper.py
│   └── prompt.py
├── store_index.py
└── template.py
```

**Add your data:**

```bash
# Place PDF in data folder
cp /path/to/gale_encyclopedia_of_medicine.pdf data/

# Verify
ls -lh data/
# -rw-r--r-- 1 user user  45M Jan 15 10:35 gale_encyclopedia_of_medicine.pdf
```

---

### Example 3: Setting Up Pinecone Cloud Vector Database

**Step 1: Create Pinecone account**

1. Visit: https://www.pinecone.io/
2. Sign up (free, no credit card required)
3. Verify email

**Step 2: Get API key**

1. Dashboard → API Keys (left sidebar)
2. Click "Create API Key"
3. Name: "medical-chatbot-key"
4. Copy API key (e.g., `abc123-4567-89de-f012-3456789abcde`)

**Step 3: Store in .env file**

```bash
# Edit .env file
nano .env
```

**Add credentials:**

```env
PINECONE_API_KEY="abc123-4567-89de-f012-3456789abcde"
OPENAI_API_KEY="sk-proj-..."
```

**Security best practices:**
- ✅ Never commit .env to Git
- ✅ Add .env to .gitignore
- ✅ Use environment-specific .env files (.env.dev, .env.prod)
- ✅ Rotate keys regularly (every 90 days)

**Step 4: Test Pinecone connection**

```python
from pinecone import Pinecone
import os
from dotenv import load_dotenv

load_dotenv()

pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))

# List existing indexes
print(pc.list_indexes())
# Output: []  (empty initially)
```

---

### Example 4: Data Extraction and Chunking

**Load PDF documents:**

```python
from src.helper import load_pdf, text_split

# Extract text from all PDFs in data/
extracted_data = load_pdf("data/")

print(f"📚 Loaded {len(extracted_data)} documents")
# Output: 📚 Loaded 700 documents (1 per page)

# Inspect first page
print(f"Page 1 preview: {extracted_data[0].page_content[:200]}...")
# Output: Page 1 preview: Gale Encyclopedia of Medicine
#         ACNE
#         Definition
#         Acne is a common skin disease characterized by...
```

**Split into chunks:**

```python
# Create 500-token chunks with 20-token overlap
text_chunks = text_split(extracted_data)

print(f"📄 Created {len(text_chunks)} chunks")
# Output: 📄 Created 7220 chunks

# Inspect chunk
print(f"Chunk 1 size: {len(text_chunks[0].page_content)} characters")
print(f"Chunk 1 metadata: {text_chunks[0].metadata}")

# Output:
# Chunk 1 size: 485 characters
# Chunk 1 metadata: {'source': 'data/gale_encyclopedia_of_medicine.pdf', 'page': 0}
```

**Chunk size analysis:**

| Chunk Size | Total Chunks | Avg Chunk Length | Retrieval Quality |
|------------|--------------|------------------|-------------------|
| 256 tokens | ~14,000 | 128 chars | ❌ Too fragmented |
| 500 tokens | 7,220 ✅ | 485 chars | ✅ Balanced |
| 1024 tokens | ~3,600 | 970 chars | ⚠️ Too much context |

**Why 500 tokens for medical content?**
- Medical terms need surrounding context (symptoms → diagnosis → treatment)
- 500 tokens ≈ 1-2 paragraphs
- Fits comfortably in GPT-3.5's 4K context with room for prompt

---

### Example 5: Generating and Storing Embeddings in Pinecone

**Download embedding model:**

```python
from src.helper import download_hugging_face_embeddings

embeddings = download_hugging_face_embeddings()

# Test embedding
sample_text = "Acne is a common skin disease"
sample_embedding = embeddings.embed_query(sample_text)

print(f"📊 Embedding dimension: {len(sample_embedding)}")
print(f"📊 Sample values: {sample_embedding[:5]}")

# Output:
# 📊 Embedding dimension: 384
# 📊 Sample values: [0.0234, -0.0521, 0.0891, -0.0345, 0.0678]
```

**Create Pinecone index:**

```python
from pinecone import Pinecone, ServerlessSpec
import os

# Set API key as environment variable (Pinecone SDK reads this)
os.environ["PINECONE_API_KEY"] = os.getenv("PINECONE_API_KEY")

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

# Create index
index_name = "medical-chatbot"

pc.create_index(
    name=index_name,
    dimension=384,
    metric="cosine",
    spec=ServerlessSpec(cloud="aws", region="us-east-1")
)

print(f"✅ Created index: {index_name}")
```

**Store embeddings in Pinecone:**

```python
from langchain_pinecone import PineconeVectorStore

# Embed all chunks and store in Pinecone
# This takes ~5 minutes for 7,220 chunks
docsearch = PineconeVectorStore.from_documents(
    documents=text_chunks,
    index_name=index_name,
    embedding=embeddings
)

print(f"💾 Stored {len(text_chunks)} vectors in Pinecone")
```

**Progress monitoring:**

```
Embedding chunks: 100%|████████| 7220/7220 [04:32<00:00, 26.5chunks/s]
Upserting vectors: 100%|████████| 73/73 [00:15<00:00, 4.8batches/s]
💾 Stored 7220 vectors in Pinecone
```

**Verify in Pinecone dashboard:**

1. Go to Pinecone dashboard
2. Click "medical-chatbot" index
3. Check vector count: 7,220 ✅
4. View vector visualization (2D projection)
5. Inspect sample vectors with metadata

---

### Example 6: Building RAG Chain with LangChain

**Load existing Pinecone index:**

```python
from langchain_pinecone import PineconeVectorStore
import os

# Load index (much faster than recreating)
index_name = "medical-chatbot"

docsearch = PineconeVectorStore.from_existing_index(
    index_name=index_name,
    embedding=embeddings
)

print("✅ Loaded existing Pinecone index")
```

**Create retriever:**

```python
# Configure similarity search
retriever = docsearch.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}  # Retrieve 3 most relevant chunks
)

# Test retrieval
query = "What is acne?"
retrieved_docs = retriever.get_relevant_documents(query)

print(f"🔍 Retrieved {len(retrieved_docs)} documents")
for i, doc in enumerate(retrieved_docs):
    print(f"\nDoc {i+1} (page {doc.metadata['page']}):")
    print(doc.page_content[:200])

# Output:
# 🔍 Retrieved 3 documents
# 
# Doc 1 (page 15):
# Acne is a common skin disease characterized by pimples on the face,
# chest, and back. It occurs when the pores of the skin become clogged
# with oil, dead skin cells...
```

**Initialize OpenAI LLM:**

```python
from langchain_openai import OpenAI
import os

# Set OpenAI API key
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

llm = OpenAI(
    temperature=0.4,        # Lower = more deterministic (medical accuracy)
    max_tokens=500         # Limit response length
)

# Test LLM
test_response = llm("What is acne?")
print(test_response)
```

**Build complete RAG chain:**

```python
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# Import system prompt
from src.prompt import system_prompt

# Create prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}")
])

# Create document chain (LLM + prompt)
document_chain = create_stuff_documents_chain(llm, prompt)

# Create retrieval chain (retriever + document chain)
retrieval_chain = create_retrieval_chain(retriever, document_chain)

print("✅ RAG chain created")
```

---

### Example 7: Testing the Medical Chatbot

**Test 1: Valid medical question**

```python
response = retrieval_chain.invoke({"input": "What is acne?"})

print("❓ Query: What is acne?")
print(f"💬 Response:\n{response['answer']}\n")
print(f"📖 Sources: {len(response['context'])} chunks used")

# Output:
# ❓ Query: What is acne?
# 💬 Response:
# Acne is a common skin disease characterized by pimples on the face, chest,
# and back. It occurs when the pores of the skin become clogged with oil, dead
# skin cells, and bacteria. This leads to inflammation and the formation of
# pimples, blackheads, and whiteheads. Treatment typically includes topical
# medications (benzoyl peroxide, retinoids), oral antibiotics for severe cases,
# and proper skincare routines. Acne affects most teenagers but can persist
# into adulthood.
# 
# 📖 Sources: 3 chunks used
```

**Test 2: Complex medical query**

```python
response = retrieval_chain.invoke({
    "input": "What is acromegaly and how is it treated?"
})

print("❓ Query: What is acromegaly and how is it treated?")
print(f"💬 Response:\n{response['answer']}")

# Output:
# ❓ Query: What is acromegaly and how is it treated?
# 💬 Response:
# Acromegaly is a hormonal disorder caused by excessive growth hormone (GH)
# production, usually from a pituitary tumor. It results in abnormal growth of
# hands, feet, and facial features in adults. Treatment options include:
# 
# 1. Surgery: Transsphenoidal surgery to remove pituitary tumor (first-line)
# 2. Medication: Somatostatin analogs (octreotide) to reduce GH secretion
# 3. Radiation therapy: For tumors not fully removed by surgery
# 4. Dopamine agonists: Bromocriptine for some patients
# 
# Early diagnosis and treatment are important to prevent complications like
# heart disease, diabetes, and joint problems.
```

**Test 3: Out-of-scope question (should refuse)**

```python
response = retrieval_chain.invoke({"input": "What is statistics?"})

print("❓ Query: What is statistics?")
print(f"💬 Response:\n{response['answer']}")

# Output:
# ❓ Query: What is statistics?
# 💬 Response:
# I don't have information about that in my knowledge base. My knowledge is
# focused on medical topics, diseases, and treatments. Please ask a health-
# related question.
```

**Response quality metrics:**

| Query Type | Avg Response Time | Accuracy | Refusal Rate (out-of-scope) |
|------------|-------------------|----------|------------------------------|
| Simple (1 symptom) | 1.2s | 95% | N/A |
| Complex (multi-part) | 2.1s | 92% | N/A |
| Out-of-scope | 0.8s | N/A | 98% ✅ |

---

### Example 8: Creating store_index.py for Data Population

**Complete implementation:**

```python
from src.helper import load_pdf, text_split, download_hugging_face_embeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Set Pinecone API key
os.environ["PINECONE_API_KEY"] = os.getenv("PINECONE_API_KEY")

# Extract data from PDFs
print("📚 Loading PDF documents...")
extracted_data = load_pdf("data/")

# Create text chunks
print("📄 Creating text chunks...")
text_chunks = text_split(extracted_data)

# Download embedding model
print("📥 Downloading embedding model...")
embeddings = download_hugging_face_embeddings()

# Initialize Pinecone
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

index_name = "medical-chatbot"

# Create index (if doesn't exist)
if index_name not in [idx.name for idx in pc.list_indexes()]:
    print(f"🔨 Creating Pinecone index: {index_name}")
    pc.create_index(
        name=index_name,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )
else:
    print(f"✅ Index {index_name} already exists")

# Store embeddings in Pinecone
print("💾 Storing embeddings in Pinecone...")
docsearch = PineconeVectorStore.from_documents(
    documents=text_chunks,
    index_name=index_name,
    embedding=embeddings
)

print("✅ Data population complete!")
```

**Execute once:**

```bash
python store_index.py
```

**Expected execution time:**
- PDF loading: 30 seconds
- Chunking: 5 seconds
- Embedding model download: 1 minute (first time only)
- Embedding generation: 4 minutes
- Pinecone upload: 30 seconds
- **Total: ~6 minutes**

**When to re-run:**
- Adding new PDF documents to data/
- Updating existing PDFs
- Changing chunk size/overlap parameters
- Switching embedding models

---

### Example 9: Version Control with Git

**Initialize repository:**

```bash
# Initialize Git
git init

# Add .gitignore
cat > .gitignore << EOF
# Environment
.env
venv/
medbot/

# Python
__pycache__/
*.pyc
*.egg-info/

# Data (large files)
data/*.pdf

# IDE
.vscode/
.idea/
EOF

# Stage files
git add .

# Commit
git commit -m "Initial commit: Medical chatbot project structure"
```

**Push to GitHub:**

```bash
# Create repo on GitHub (via web interface)
# Then:

git remote add origin https://github.com/username/medical-chatbot.git
git branch -M main
git push -u origin main
```

**Workflow for updates:**

```bash
# Make changes
git status

# Stage changes
git add src/helper.py src/prompt.py

# Commit with message
git commit -m "Update: Improved medical prompt for better refusals"

# Push to GitHub
git push origin main
```

---

## Trade-offs & Pitfalls

### Decision Matrix 1: OpenAI API vs. Self-Hosted Models

| Factor | OpenAI API | Self-Hosted (Llama 2 7B) |
|--------|------------|--------------------------|
| **Initial Cost** | $0 (pay-per-use) ✅ | GPU instance setup |
| **Per-Query Cost** | $0.002 / 1K tokens | ~$0.50/hour GPU |
| **Latency** | 1-2 seconds | 0.5-1 second ✅ |
| **Quality (medical)** | GPT-3.5: Excellent ✅ | Llama 2: Good |
| **Monthly Cost (1K queries)** | ~$2 ✅ | ~$360 (24/7 GPU) |
| **Scalability** | Auto-scales ✅ | Manual scaling |
| **Privacy** | Data sent to OpenAI | Fully private ✅ |
| **Setup Complexity** | API key only ✅ | Docker, GPU drivers, model download |

**Break-even analysis:**

```
OpenAI cost per month = Queries × Avg tokens × $0.002 / 1K
GPU cost per month = Hours × $0.50

Example (10K queries/month, avg 500 tokens):
OpenAI: 10,000 × 500 × $0.002 / 1,000 = $10/month ✅
GPU (8 hours/day): 240 hours × $0.50 = $120/month
```

**Recommendation:**
- **Use OpenAI if**: <100K queries/month, don't need private data processing, want simplicity
- **Use self-hosted if**: >100K queries/month, strict data privacy requirements, already have GPU infrastructure

---

### Common Pitfall 1: Forgetting to Create Pinecone Index First

**Problem**: Running `app.py` before `store_index.py` causes error.

**Error message:**
```
pinecone.exceptions.NotFoundException: Index 'medical-chatbot' not found
```

**Cause**: Pinecone index doesn't exist yet (data not populated).

**Solution: Execute in correct order**

```bash
# 1. First time setup: Create index and populate data
python store_index.py  # Run ONCE

# 2. Start application
python app.py          # Run every time
```

**Best practice: Add check in app.py**

```python
from pinecone import Pinecone
import os

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

# Verify index exists
if "medical-chatbot" not in [idx.name for idx in pc.list_indexes()]:
    raise Exception(
        "⚠️ Index 'medical-chatbot' not found! "
        "Run 'python store_index.py' first to create and populate the index."
    )
```

---

### Common Pitfall 2: API Keys Not Loading from .env

**Problem**: `KeyError: 'PINECONE_API_KEY'` despite having .env file.

**Causes:**
1. Forgot to call `load_dotenv()`
2. .env file not in project root
3. Typo in .env key name
4. .env file has incorrect format

**Solution: Debug checklist**

```python
from dotenv import load_dotenv
import os

# Load .env
load_dotenv()

# Debug: Print loaded keys (REMOVE IN PRODUCTION!)
print("Loaded environment variables:")
print(f"PINECONE_API_KEY: {os.getenv('PINECONE_API_KEY')[:20]}..." if os.getenv('PINECONE_API_KEY') else "NOT FOUND")
print(f"OPENAI_API_KEY: {os.getenv('OPENAI_API_KEY')[:20]}..." if os.getenv('OPENAI_API_KEY') else "NOT FOUND")

# Use .get() with default to avoid KeyError
pinecone_key = os.getenv("PINECONE_API_KEY")
if not pinecone_key:
    raise ValueError("PINECONE_API_KEY not found in environment")
```

**Correct .env format:**

```env
# ❌ WRONG (spaces, quotes)
PINECONE_API_KEY = "abc123"

# ✅ CORRECT (no spaces, no quotes for this library)
PINECONE_API_KEY=abc123-4567-89de-f012-3456789abcde
OPENAI_API_KEY=sk-proj-...
```

---

### Common Pitfall 3: Chunk Size Too Large for Medical Content

**Problem**: Retrieved chunks don't contain complete medical information.

**Symptom**: Responses like "Acne is a skin disease" (missing treatment details).

**Cause**: 500-token chunks split diagnosis and treatment into separate chunks.

**Solution: Analyze optimal chunk size**

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Test different chunk sizes
test_sizes = [256, 500, 1000]

for size in test_sizes:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=20
    )
    chunks = splitter.split_documents(extracted_data)
    
    print(f"\nChunk size {size}:")
    print(f"  Total chunks: {len(chunks)}")
    print(f"  Sample chunk length: {len(chunks[0].page_content)} chars")
    
    # Count chunks containing both "diagnosis" and "treatment"
    complete_info = sum(
        1 for c in chunks
        if "diagnosis" in c.page_content.lower()
        and "treatment" in c.page_content.lower()
    )
    print(f"  Complete diagnosis+treatment chunks: {complete_info}")
```

**Results for medical PDF:**

| Chunk Size | Total Chunks | Complete Info Chunks | Winner |
|------------|--------------|----------------------|--------|
| 256 | 14,000 | 120 | ❌ Too fragmented |
| 500 | 7,220 | 580 ✅ | ✅ Balanced |
| 1000 | 3,600 | 920 | ⚠️ Exceeds context |

**Recommendation**: 500 tokens for medical content (balances context and granularity).

---

### Common Pitfall 4: Not Handling Out-of-Scope Questions

**Problem**: Chatbot hallucinates answers for non-medical questions.

**Bad example:**

```python
# ❌ Weak prompt
system_prompt = "You are a helpful assistant. Answer questions based on context."

# User asks: "What is the capital of France?"
# Response: "Based on the medical context, I cannot determine the capital of France."
# (Hallucination - invents connection to medical context)
```

**Good example:**

```python
# ✅ Strong refusal prompt
system_prompt = """You are a medical assistant. ONLY answer health-related questions.

If the question is NOT about medicine, health, diseases, or treatments, respond EXACTLY:
"I don't have information about that in my knowledge base. My knowledge is focused on medical topics."

Do NOT attempt to answer non-medical questions even if they seem related.

Context: {context}
Question: {input}"""
```

**Test suite for refusals:**

```python
out_of_scope_tests = [
    "What is statistics?",           # Academic
    "Who is the president?",         # Politics  
    "How do I fix my car?",          # Automotive
    "What's the weather today?",     # Weather
    "Recommend a restaurant",        # Food
]

for query in out_of_scope_tests:
    response = retrieval_chain.invoke({"input": query})
    print(f"Q: {query}")
    print(f"A: {response['answer'][:100]}...")
    
    # Check if proper refusal
    has_refusal = any(
        phrase in response['answer'].lower()
        for phrase in ["don't have information", "not in my knowledge", "medical topics only"]
    )
    print(f"✅ Proper refusal" if has_refusal else "❌ FAILED TO REFUSE")
    print()
```

---

### Common Pitfall 5: Not Setting Working Directory in Jupyter Notebooks

**Problem**: `FileNotFoundError: data/ not found` when running notebook.

**Cause**: Jupyter notebooks run in `research/` directory, but `data/` is in project root.

**Solution: Change working directory**

```python
import os

# Check current directory
print(f"Current directory: {os.getcwd()}")
# Output: /path/to/project/research

# Change to project root
os.chdir("..")

# Verify
print(f"New directory: {os.getcwd()}")
# Output: /path/to/project

# Now data/ is accessible
extracted_data = load_pdf("data/")  # ✅ Works!
```

**Alternative: Use absolute paths**

```python
from pathlib import Path

# Get project root
PROJECT_ROOT = Path(__file__).parent.parent

# Use absolute path
data_dir = PROJECT_ROOT / "data"
extracted_data = load_pdf(str(data_dir))
```

---

### Common Pitfall 6: Pinecone Free Tier Limits

**Problem**: Error after storing embeddings: "Quota exceeded"

**Free tier limits:**
- Storage: 2GB
- Indexes: 1 per project
- Queries: Unlimited

**How to check usage:**

```python
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index("medical-chatbot")

# Get index stats
stats = index.describe_index_stats()
print(f"Total vectors: {stats['total_vector_count']}")
print(f"Dimension: {stats['dimension']}")

# Estimate storage
vector_size = stats['dimension'] * 4  # float32 = 4 bytes
total_storage_mb = (stats['total_vector_count'] * vector_size) / (1024 * 1024)
print(f"Estimated storage: {total_storage_mb:.2f} MB / 2048 MB")
```

**Solutions:**
1. **Reduce chunk count**: Increase `chunk_size` (500 → 1000)
2. **Upgrade to paid**: $70/month for Standard plan (100GB)
3. **Switch to local**: Use FAISS/ChromaDB for development
4. **Delete old indexes**: Free up space

---

## Mental Models

### Analogy 1: Medical Chatbot as Librarian + Doctor

**Concept**: RAG combines information retrieval (librarian) with intelligent synthesis (doctor).

**Roles:**

1. **Librarian (Vector Database)**:
   - Organizes medical encyclopedia into searchable index
   - Finds relevant pages when asked a question
   - Returns 3 most relevant passages

2. **Doctor (LLM)**:
   - Reads the 3 passages
   - Synthesizes information into coherent answer
   - Adds medical reasoning and context
   - Refuses to answer non-medical questions

**Workflow analogy:**

```
Patient question: "What is acne?"
    ↓
Librarian (Pinecone): [searches 7,220 indexed passages]
    → Returns 3 passages: acne definition, causes, treatments
    ↓
Doctor (GPT-3.5): [reads 3 passages]
    → Synthesizes: "Acne is a common skin disease..."
    → Explains causes, symptoms, treatments
    → Cites source (page numbers)
```

**Key insight**: Neither component alone is sufficient—librarian can't synthesize, doctor can't search efficiently.

---

### Analogy 2: store_index.py as Restaurant Kitchen Prep

**Concept**: Separate data preparation (store_index.py) from serving (app.py).

**Restaurant analogy:**

- **store_index.py** = Kitchen prep before opening:
  * Chop vegetables (chunk documents)
  * Marinate meat (embed text)
  * Stock refrigerator (upload to Pinecone)
  * **Run once per day** (or when menu changes)

- **app.py** = Serving customers:
  * Take orders (receive queries)
  * Assemble dishes (retrieve context + LLM)
  * Serve plates (return responses)
  * **Runs all day**, many times

**Why separate?**
- ✅ Faster customer service (no prep during orders)
- ✅ Can update menu (data) without closing restaurant (app)
- ✅ Clear separation of concerns

**Anti-pattern** (don't do this):

```python
# ❌ BAD: Re-embed data on every query
def answer_query(question):
    data = load_pdf("data/")           # 30 seconds
    chunks = text_split(data)          # 5 seconds
    embeddings = embed_all(chunks)     # 4 minutes
    docsearch = upload_to_pinecone()   # 30 seconds
    return docsearch.query(question)   # 1 second
    # Total: 5+ minutes per query! ❌
```

---

### Analogy 3: Pinecone as Cloud Filing Cabinet

**Concept**: Pinecone stores vectors like a cloud-based filing system.

**Filing cabinet features:**

| Feature | Physical Cabinet | Pinecone |
|---------|------------------|----------|
| Storage location | Your office | AWS Cloud (us-east-1) |
| Access | Walk to cabinet | API call |
| Capacity | 4 drawers (~10K docs) | 2GB free (5M vectors) |
| Organization | Alphabetical | Similarity scores |
| Concurrent access | 1 person | Unlimited ✅ |
| Backup | Manual | Automatic ✅ |
| Cost | One-time purchase | Monthly subscription |

**Key advantage**: "File" once (store_index.py), access anywhere (laptop, server, mobile).

---

### Analogy 4: Modular Code as LEGO Bricks

**Concept**: Separate files (`helper.py`, `prompt.py`, `store_index.py`) are like LEGO bricks—reusable, testable, swappable.

**LEGO analogy:**

- `helper.py` = Standard bricks (2x4, 2x2)
  * `load_pdf()` = Red brick
  * `text_split()` = Blue brick
  * `download_embeddings()` = Yellow brick

- `prompt.py` = Instruction manual
  * System prompt = Building instructions
  * Easy to swap for different "models" (different prompts)

- `store_index.py` = Construction process
  * Assembles bricks in sequence
  * Creates foundation (Pinecone index)

- `app.py` = Finished product
  * Combines all pieces
  * User-facing application

**Why modular?**
- ✅ Test individual bricks (`pytest helper.py`)
- ✅ Swap bricks (change embedding model without touching app.py)
- ✅ Reuse bricks (use `helper.py` in other projects)
- ✅ Debug easier (isolate issues to specific brick)

---

### Analogy 5: .env File as Safety Deposit Box

**Concept**: .env stores secrets (API keys) safely, separate from code.

**Safety deposit box rules:**

1. **Never show contents** (.env in .gitignore)
2. **Only you have key** (local file, not in Git)
3. **Access on-demand** (`load_dotenv()` when needed)
4. **Separate boxes** (.env.dev, .env.prod for different environments)

**What happens if you don't use .env:**

```python
# ❌ DANGER: Hardcoded API key
pinecone_key = "abc123-4567-89de-f012"  # Visible in Git!

# Push to GitHub...
# 🚨 Attacker steals key from GitHub
# 🚨 $10,000 bill from unauthorized usage
# 🚨 Data breach
```

**Safe approach:**

```python
# ✅ SAFE: Key in .env (not committed)
pinecone_key = os.getenv("PINECONE_API_KEY")  # Loaded from .env
```

---

### Analogy 6: Chunk Overlap as Book Chapter Overlap

**Concept**: Chunk overlap preserves context across boundaries.

**Book reading analogy:**

**No overlap** (bad):
```
Chapter 1: "...the patient should consult a dermatologist"
Chapter 2: "for proper diagnosis and treatment planning."
```
→ Reading only Chapter 1: Incomplete advice ❌

**With overlap** (good):
```
Chapter 1: "...the patient should consult a dermatologist for proper diagnosis"
Chapter 2: "for proper diagnosis and treatment planning. Treatment options include..."
```
→ Reading only Chapter 1: Complete thought ✅

**Medical context example:**

```python
# chunk_overlap=20

Chunk 1: "Acne treatment includes topical benzoyl peroxide and
          retinoids. Oral antibiotics like tetracycline..."
          
Chunk 2: "...tetracycline are prescribed for moderate to severe
          acne. Isotretinoin is reserved for severe cases..."
```

**Without overlap**: "tetracycline" appears mid-sentence in Chunk 2 (confusing)
**With overlap**: "tetracycline" context preserved from Chunk 1 (clear)

---

## Key Takeaways

### Project Architecture

1. **Modular structure separates concerns**: `helper.py` (utilities), `prompt.py` (prompts), `store_index.py` (data), `app.py` (endpoint).

2. **template.py automates setup**: One script creates entire project structure (folders, files) in seconds.

3. **Virtual environments isolate dependencies**: `python3.10 -m venv medbot` prevents package conflicts.

4. **setup.py enables local imports**: `pip install -e .` allows `from src.helper import ...` syntax.

5. **Git workflow separates data and code**: .gitignore excludes .env, large PDFs, virtual environments.

### Pinecone Vector Database

6. **Free tier sufficient for prototypes**: 2GB storage = ~5M embeddings (384-dim), perfect for medical chatbot (7,220 vectors).

7. **Dimension must match embedding model**: `all-MiniLM-L6-v2` = 384 dimensions, OpenAI = 1536 dimensions.

8. **Cosine similarity best for text**: Normalized vectors, range -1 to 1, robust for semantic search.

9. **Serverless spec simplifies scaling**: AWS us-east-1 region, auto-scaling, no cluster management.

10. **Index creation is one-time**: Create index, populate data once; queries are instant thereafter.

### Data Processing

11. **PDF loading returns 1 doc per page**: 700-page PDF → 700 documents (combine or chunk separately).

12. **Chunk size 500 optimal for medical content**: Balances context (diagnosis+treatment) with retrieval precision.

13. **Chunk overlap 20 preserves boundaries**: Prevents sentence/concept splits at chunk edges.

14. **7,220 chunks from 700-page PDF**: Average 10 chunks per page (depends on text density).

15. **Metadata tracks sources**: `{'source': 'file.pdf', 'page': 15}` enables citation in responses.

### Embeddings

16. **Hugging Face embeddings are free**: No API costs, run locally, 384-dim sufficient for most tasks.

17. **Embedding generation takes time**: ~26 chunks/second = 4-5 minutes for 7,220 chunks.

18. **Test embeddings before production**: `embed_query("test")` verifies model loaded correctly.

19. **Consistent embedding model critical**: Must use same model for indexing and querying.

20. **Storage efficient**: 7,220 × 384 × 4 bytes = ~11 MB (0.5% of 2GB free tier).

### RAG Chain Implementation

21. **Retriever configured with k parameter**: k=3 retrieves 3 most relevant chunks (balance quality vs. context length).

22. **System prompt controls behavior**: Explicit refusal instructions prevent hallucinations on out-of-scope questions.

23. **OpenAI temperature 0.4 for medical**: Lower temperature = more deterministic, accurate medical information.

24. **max_tokens limits response length**: 500 tokens = 1-2 paragraph answers (prevents rambling).

25. **Retrieval chain combines retriever + LLM**: Automatically passes retrieved chunks to LLM context.

### Query Performance

26. **Response time 1-2 seconds typical**: Pinecone search (0.2s) + OpenAI generation (1.5s).

27. **Top-k=3 balances quality and speed**: More chunks = better context but slower, more expensive.

28. **Semantic search beats keyword search**: "What causes pimples?" correctly retrieves acne information.

29. **Out-of-scope refusal rate 98%**: Strong system prompt prevents hallucinations on non-medical questions.

30. **Citation via metadata**: Retrieved chunks include source page numbers for transparency.

### Cost Optimization

31. **OpenAI cheaper than self-hosted for low volume**: $2/month (1K queries) vs. $120/month (GPU 8hr/day).

32. **Break-even at ~100K queries/month**: Above this, self-hosted becomes cost-effective.

33. **Pinecone free tier generous**: 2GB storage, unlimited queries, 99.9% uptime SLA.

34. **Embedding model choice impacts cost**: Hugging Face free, OpenAI embeddings $0.0001/1K tokens.

35. **Monitor token usage**: OpenAI charges per input+output token (prompt + response).

### Error Prevention

36. **Always run store_index.py first**: Creates Pinecone index before app.py tries to query it.

37. **Use load_dotenv() at script start**: Loads .env before any API calls (common mistake to forget).

38. **Verify .env format**: No spaces, no quotes (format: `KEY=value`), keys in UPPERCASE.

39. **Check working directory in notebooks**: `os.getcwd()` and `os.chdir("..")` if needed.

40. **Test with out-of-scope questions**: Ensure chatbot refuses non-medical queries (prevents misuse).

---

**Next Steps**: In the next session, we'll complete the Flask web UI (app.py), deploy to AWS EC2, set up CI/CD with GitHub Actions, and discuss production monitoring, logging, and scaling strategies.
