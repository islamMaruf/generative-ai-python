# Chapter 23: LlamaIndex Framework - Building Multi-Document RAG Systems

## Concept Overview

### Beyond LangChain: The LlamaIndex Alternative

While LangChain dominates conversations about LLM frameworks, **LlamaIndex** (formerly GPT Index) offers a compelling alternative specifically optimized for **data-centric applications**. Where LangChain excels at agent orchestration and complex chains, LlamaIndex shines at:

1. **Document ingestion** at scale (PDFs, DOCXs, images, videos)
2. **Intelligent indexing** with multiple strategies (vector, tree, keyword)
3. **Query engines** optimized for retrieval-augmented generation
4. **Production-ready patterns** for knowledge base applications

**Core philosophy difference:**
- **LangChain**: "Chain together any components" (general-purpose toolkit)
- **LlamaIndex**: "Connect your data to LLMs" (data-first approach)

Both frameworks solve similar problems but with different paradigms. LlamaIndex's opinionated design often results in **cleaner code for RAG applications** with fewer lines and better defaults.

### Why LlamaIndex?

**Advantages over LangChain:**

1. **Simpler API for common tasks**: Loading documents requires 1 line vs. 5+ in LangChain
2. **Built-in local vector storage**: No external database needed for small projects
3. **Unified document loader**: `SimpleDirectoryReader` handles all formats automatically
4. **Better query engine**: Sub-question decomposition, citation extraction built-in
5. **Production-focused**: Persistence, caching, and streaming out-of-the-box

**When to choose LlamaIndex:**
- ✅ Building document Q&A systems
- ✅ Knowledge base applications
- ✅ Research/documentation chatbots
- ✅ Internal company wikis with LLM interface

**When to stick with LangChain:**
- Building multi-step agents with tools
- Complex decision-making workflows
- Need extensive third-party integrations
- Already invested in LangChain ecosystem

### Project Overview: Multi-Document Chat

This chapter builds a **production-ready multi-document chat system** that:

1. **Ingests** multiple document types (PDF, DOCX, TXT, images)
2. **Chunks** content intelligently (respecting context windows)
3. **Embeds** using Hugging Face models (free, local)
4. **Stores** vectors in local knowledge base (no external DB)
5. **Queries** with Google PaLM 2 (free API, 8K context)
6. **Responds** with citations and source attribution

**Real-world use case**: Answer questions about company documentation, research papers, or personal knowledge base using natural language.

---

## Core Theory

### LlamaIndex Architecture: Data Connectors → Indexes → Query Engines

LlamaIndex follows a three-stage pipeline:

```
[Data Connectors] → [Indexes] → [Query Engines]
       ↓                ↓              ↓
  Load Documents   Build Vectors   Execute Queries
```

#### Stage 1: Data Connectors

**Purpose**: Load data from any source into Document objects.

**Document structure:**
```python
class Document:
    text: str           # Document content
    metadata: dict      # Source, page number, etc.
    id_: str           # Unique identifier
```

**Loaders available:**
- `SimpleDirectoryReader`: Auto-detects file types (PDF, DOCX, TXT, MD, images)
- `PDFReader`: Advanced PDF parsing with layout detection
- `NotionPageReader`: Import Notion pages
- `SlackReader`: Ingest Slack conversations
- `DatabaseReader`: Query SQL/NoSQL databases

**Key advantage**: Unlike LangChain's format-specific loaders, `SimpleDirectoryReader` handles **all formats automatically**:

```python
# LangChain (verbose)
from langchain.document_loaders import PDFLoader, TextLoader, Docx2txtLoader

pdf_loader = PDFLoader("doc1.pdf")
txt_loader = TextLoader("doc2.txt")
docx_loader = Docx2txtLoader("doc3.docx")

pdf_docs = pdf_loader.load()
txt_docs = txt_loader.load()
docx_docs = docx_loader.load()
all_docs = pdf_docs + txt_docs + docx_docs

# LlamaIndex (concise)
from llama_index import SimpleDirectoryReader

documents = SimpleDirectoryReader("./data").load_data()  # Handles all formats!
```

#### Stage 2: Indexes

**Purpose**: Structure documents for efficient retrieval.

**Index types:**

1. **VectorStoreIndex** (most common):
   - Converts documents to embeddings
   - Stores in vector database (local or external)
   - Retrieves via semantic similarity
   - Best for: Q&A, semantic search

2. **TreeIndex**:
   - Builds hierarchical tree structure
   - Summarizes content at each level
   - Retrieves by traversing tree
   - Best for: Summarization, hierarchical data

3. **KeywordTableIndex**:
   - Extracts keywords from documents
   - Creates inverted index (keyword → docs)
   - Retrieves by keyword matching
   - Best for: Exact phrase search, structured data

4. **ListIndex**:
   - Simple sequential list of documents
   - No preprocessing required
   - Retrieves by scanning all documents
   - Best for: Small datasets, simple retrieval

**This chapter focuses on VectorStoreIndex** (90% of use cases).

**Index creation process:**
```
Documents → Chunking → Embedding → Vector Storage
```

**Chunking parameters:**
- `chunk_size`: Tokens per chunk (default: 1024, range: 256-2048)
- `chunk_overlap`: Overlap between chunks (default: 20, range: 0-200)

**Why overlap matters:**
```
Chunk 1: "...the transformer architecture uses self-attention mechanisms..."
Chunk 2: "self-attention mechanisms to process sequences in parallel..."
          ↑ Overlap preserves context across boundaries
```

#### Stage 3: Query Engines

**Purpose**: Execute queries against indexes and generate responses.

**Query engine types:**

1. **RetrieverQueryEngine** (default):
   - Retrieve top-k chunks
   - Synthesize response from chunks
   - Fast, straightforward

2. **SubQuestionQueryEngine**:
   - Decomposes complex query into sub-questions
   - Answers each sub-question
   - Combines into final answer
   - Best for: Multi-hop reasoning

3. **RouterQueryEngine**:
   - Routes query to appropriate index
   - Useful with multiple data sources
   - Best for: Mixed data types (docs + tables)

4. **TreeQueryEngine**:
   - Traverses tree index
   - Aggregates responses hierarchically
   - Best for: Summarization tasks

**Query flow (RetrieverQueryEngine):**
```
User Query
    ↓
Embed Query (same model as documents)
    ↓
Similarity Search (retrieve top-k chunks)
    ↓
Construct Prompt (query + retrieved chunks)
    ↓
LLM Generation (synthesize answer)
    ↓
Response (with optional citations)
```

---

### ServiceContext: The Configuration Hub

**ServiceContext** centralizes all configuration:

```python
from llama_index import ServiceContext

service_context = ServiceContext.from_defaults(
    llm=llm,                    # Which LLM to use
    embed_model=embed_model,    # Which embedding model
    chunk_size=1024,            # Chunking parameters
    chunk_overlap=20,
    num_output=256              # Max output tokens
)
```

**Why ServiceContext?**
- **Centralized config**: Change LLM/embeddings in one place
- **Reusable**: Pass to multiple indexes
- **Testable**: Easy to swap components for testing
- **Production-ready**: Environment-based configuration

**Component hierarchy:**
```
ServiceContext
├── LLM (generation)
├── Embed Model (vectorization)
├── Node Parser (chunking)
├── Prompt Helper (prompt construction)
└── LLM Predictor (prediction logic)
```

---

### Local Vector Storage vs. External Databases

LlamaIndex defaults to **local vector storage** (JSON files), unlike LangChain which requires external databases.

**Local storage architecture:**
```
./storage/
├── docstore.json           # Document contents
├── index_store.json        # Index metadata
├── vector_store.json       # Vector embeddings
└── graph_store.json        # Graph relationships (optional)
```

**Advantages:**
- ✅ Zero setup (no Docker, no cloud accounts)
- ✅ Version control friendly (commit to Git)
- ✅ Fast for <10K documents
- ✅ Free (no database costs)

**Disadvantages:**
- ❌ Doesn't scale beyond 50K documents
- ❌ No concurrent writes (single-process only)
- ❌ Entire index loaded into memory

**External vector databases (optional):**
- Pinecone, Weaviate, ChromaDB
- Use for: >50K documents, multi-user applications
- Integration: 2-3 lines of code

**Decision matrix:**

| Scenario | Storage Choice |
|----------|----------------|
| Personal knowledge base (<1K docs) | Local storage ✅ |
| Team documentation (<10K docs) | Local storage ✅ |
| Company wiki (10K-50K docs) | ChromaDB (self-hosted) |
| Production app (>50K docs) | Pinecone/Weaviate (cloud) |

---

## Practical Examples

### Example 1: Installation and Setup

**Step 1: Install LlamaIndex and dependencies**

```bash
# Core library
pip install llama-index==0.9.0

# Document loaders
pip install pypdf         # PDF support
pip install docx2txt      # DOCX support
pip install pillow        # Image support

# LLM and embeddings
pip install google-generativeai    # Google PaLM 2
pip install sentence-transformers  # Hugging Face embeddings
```

**Step 2: Verify installation**

```python
import llama_index

print(f"LlamaIndex version: {llama_index.__version__}")
# Output: LlamaIndex version: 0.9.0

# Check available classes
from llama_index import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    ServiceContext,
    StorageContext,
    load_index_from_storage
)

print("✅ All imports successful")
```

**Step 3: Prepare data directory**

```bash
# Create data directory
mkdir data

# Add sample documents
# data/
# ├── llama_index_docs.docx
# ├── yolo_paper.pdf
# └── readme.txt
```

---

### Example 2: Loading Documents with SimpleDirectoryReader

**Load all documents from directory:**

```python
from llama_index import SimpleDirectoryReader

# Load all supported formats automatically
documents = SimpleDirectoryReader("./data").load_data()

print(f"📚 Loaded {len(documents)} documents")

# Inspect first document
doc = documents[0]
print(f"\n📄 Document 1:")
print(f"  Text length: {len(doc.text)} characters")
print(f"  Metadata: {doc.metadata}")
print(f"  Preview: {doc.text[:200]}...")

# Output:
# 📚 Loaded 3 documents
# 
# 📄 Document 1:
#   Text length: 45230 characters
#   Metadata: {'file_path': './data/llama_index_docs.docx', 'file_name': 'llama_index_docs.docx'}
#   Preview: LlamaIndex is a data framework for LLM applications. It provides tools
#            for ingestion, management, and querying of your external data...
```

**Advanced loading options:**

```python
# Load specific file types only
pdf_documents = SimpleDirectoryReader(
    "./data",
    file_extractor={".pdf": "default"}  # Only PDFs
).load_data()

# Recursive directory loading
documents = SimpleDirectoryReader(
    "./data",
    recursive=True  # Include subdirectories
).load_data()

# Exclude certain files
documents = SimpleDirectoryReader(
    "./data",
    exclude=["temp.txt", "draft.pdf"]
).load_data()

# Custom file metadata
documents = SimpleDirectoryReader(
    "./data",
    file_metadata=lambda filename: {"source": filename, "category": "docs"}
).load_data()
```

**Verify document structure:**

```python
# Iterate through documents
for i, doc in enumerate(documents):
    print(f"Document {i+1}:")
    print(f"  File: {doc.metadata.get('file_name', 'Unknown')}")
    print(f"  Size: {len(doc.text)} chars")
    print(f"  ID: {doc.id_}")
    print()

# Output:
# Document 1:
#   File: llama_index_docs.docx
#   Size: 45230 chars
#   ID: 550e8400-e29b-41d4-a716-446655440000
# 
# Document 2:
#   File: yolo_paper.pdf
#   Size: 32150 chars
#   ID: 6ba7b810-9dad-11d1-80b4-00c04fd430c8
```

---

### Example 3: Configuring LLM and Embeddings

**Step 1: Set up Google PaLM 2 (free API)**

```python
import os
from llama_index.llms import PaLM

# Get API key from https://makersuite.google.com/app/apikey
os.environ["GOOGLE_API_KEY"] = "YOUR_PALM_API_KEY"

# Initialize PaLM 2
llm = PaLM()

# Test LLM
response = llm.complete("What is LlamaIndex?")
print(response.text)

# Output:
# LlamaIndex is a data framework for building LLM applications. It provides
# tools to connect custom data sources to large language models.
```

**Alternative: Use OpenAI (if you prefer)**

```python
from llama_index.llms import OpenAI

os.environ["OPENAI_API_KEY"] = "sk-..."

llm = OpenAI(
    model="gpt-3.5-turbo",
    temperature=0.7,
    max_tokens=256
)
```

**Step 2: Set up Hugging Face embeddings (free, local)**

```python
from llama_index.embeddings import HuggingFaceEmbedding

# Download embedding model (runs locally)
embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Test embedding
text = "LlamaIndex is awesome!"
embedding = embed_model.get_text_embedding(text)

print(f"📊 Embedding dimension: {len(embedding)}")
print(f"📊 Sample values: {embedding[:5]}")

# Output:
# 📊 Embedding dimension: 384
# 📊 Sample values: [0.0234, -0.0521, 0.0891, -0.0345, 0.0678]
```

**Embedding model comparison:**

| Model | Dimensions | Speed | Quality | Use Case |
|-------|------------|-------|---------|----------|
| all-MiniLM-L6-v2 | 384 | Fast | Good | General purpose ✅ |
| all-mpnet-base-v2 | 768 | Medium | Better | Higher accuracy |
| instructor-large | 768 | Slow | Best | Domain-specific |

**Step 3: Create ServiceContext**

```python
from llama_index import ServiceContext

service_context = ServiceContext.from_defaults(
    llm=llm,
    embed_model=embed_model,
    chunk_size=1024,         # Tokens per chunk
    chunk_overlap=20,        # Overlap for context preservation
    num_output=256           # Max LLM output tokens
)

print("✅ ServiceContext configured")
```

**Why these parameters?**
- `chunk_size=1024`: Balances context vs. precision (default: 1024, range: 256-2048)
- `chunk_overlap=20`: Preserves context across boundaries (default: 20, range: 0-200)
- `num_output=256`: PaLM 2 limit (OpenAI: up to 4096)

---

### Example 4: Creating and Persisting Vector Index

**Step 1: Create vector index from documents**

```python
from llama_index import VectorStoreIndex

# Create index (this takes time - chunks, embeds, stores)
print("🔨 Building index...")
index = VectorStoreIndex.from_documents(
    documents,
    service_context=service_context,
    show_progress=True  # Show progress bar
)

print("✅ Index created")

# What happened internally:
# 1. Documents split into chunks (based on chunk_size)
# 2. Each chunk embedded using HuggingFace model
# 3. Vectors stored in local storage (./storage)
```

**Progress output:**
```
🔨 Building index...
Parsing documents: 100%|████████████| 3/3 [00:01<00:00]
Generating embeddings: 100%|████████████| 127/127 [00:08<00:00, 15.2chunks/s]
✅ Index created
```

**Step 2: Persist index to disk**

```python
# Save index to local storage
index.storage_context.persist()

print("💾 Index saved to ./storage/")

# Verify files created
import os
storage_files = os.listdir("./storage")
print(f"📁 Storage files: {storage_files}")

# Output:
# 💾 Index saved to ./storage/
# 📁 Storage files: ['docstore.json', 'index_store.json', 'vector_store.json']
```

**Storage file contents (peek):**

```python
import json

# Docstore (document contents)
with open("./storage/docstore.json") as f:
    docstore = json.load(f)
    print(f"📚 Documents stored: {len(docstore['docstore/data'])}")

# Vector store (embeddings)
with open("./storage/vector_store.json") as f:
    vector_store = json.load(f)
    print(f"🔢 Vectors stored: {len(vector_store['embedding_dict'])}")

# Output:
# 📚 Documents stored: 127 chunks
# 🔢 Vectors stored: 127 embeddings
```

**Step 3: Load index from storage (subsequent runs)**

```python
from llama_index import StorageContext, load_index_from_storage

# Load existing index (much faster than rebuilding)
storage_context = StorageContext.from_defaults(persist_dir="./storage")
index = load_index_from_storage(storage_context)

print("✅ Index loaded from storage")

# Why reload?
# - Avoid re-embedding (saves time and API calls)
# - Persistent across sessions
# - Share index with team (commit ./storage to Git)
```

---

### Example 5: Querying with Query Engine

**Step 1: Create query engine**

```python
# Create query engine from index
query_engine = index.as_query_engine()

print("🔍 Query engine ready")
```

**Step 2: Execute queries**

```python
# Query 1: About LlamaIndex
response = query_engine.query("What is LlamaIndex?")

print("❓ Query: What is LlamaIndex?")
print(f"💬 Response: {response.response}")
print(f"📖 Sources: {[node.metadata for node in response.source_nodes]}")

# Output:
# ❓ Query: What is LlamaIndex?
# 💬 Response: LlamaIndex is a data framework for building applications with 
#            large language models. It provides a comprehensive toolkit for 
#            integration, management, and query of your external data so that 
#            you can use it with your LLM app.
# 📖 Sources: [{'file_name': 'llama_index_docs.docx', 'page': 1}]
```

**Query 2: Domain-specific (YOLO paper)**

```python
response = query_engine.query("What is YOLO in computer vision?")

print("❓ Query: What is YOLO?")
print(f"💬 Response: {response.response}")

# Output:
# ❓ Query: What is YOLO?
# 💬 Response: YOLO (You Only Look Once) is a real-time object detection 
#            algorithm. It's a regression-based approach that takes an image 
#            as input and outputs bounding boxes and class labels in a single 
#            forward pass. This makes it extremely fast compared to region-based 
#            methods like R-CNN.
```

**Query 3: Out-of-context question (should refuse)**

```python
response = query_engine.query("Who is the president of the United States?")

print("❓ Query: Who is the president?")
print(f"💬 Response: {response.response}")

# Output:
# ❓ Query: Who is the president?
# 💬 Response: I don't have information about that in the provided context. 
#            The documents focus on LlamaIndex documentation and computer 
#            vision papers.
```

**Query configuration (advanced):**

```python
# Custom query engine with parameters
query_engine = index.as_query_engine(
    similarity_top_k=5,           # Retrieve top 5 chunks (default: 2)
    response_mode="tree_summarize", # Summarize mode
    verbose=True                  # Print retrieval details
)

response = query_engine.query("Explain transformers")

# Verbose output shows:
# 🔍 Retrieved 5 nodes
# 📄 Node 1: Score=0.82, Source=llama_index_docs.docx
# 📄 Node 2: Score=0.76, Source=yolo_paper.pdf
# ...
```

---

### Example 6: Displaying Responses with Formatting

**IPython/Jupyter display (recommended):**

```python
from IPython.display import Markdown, display

response = query_engine.query("What are the key features of LlamaIndex?")

# Display as formatted Markdown
display(Markdown(str(response.response)))
```

**Output (rendered Markdown):**
> **Key features of LlamaIndex:**
> 
> 1. **Data Connectors**: Ingest data from various sources (APIs, databases, PDFs)
> 2. **Data Indexes**: Structure your data for efficient querying
> 3. **Query Interface**: Natural language querying with automatic retrieval
> 4. **LLM Integration**: Works with OpenAI, PaLM, Hugging Face models
> 5. **Production Ready**: Includes caching, streaming, and persistence

**Terminal display (plain text):**

```python
response = query_engine.query("Summarize YOLO algorithm")

print("=" * 60)
print("QUERY:", response.query)
print("=" * 60)
print("RESPONSE:")
print(response.response)
print("=" * 60)
print("SOURCES:")
for i, node in enumerate(response.source_nodes, 1):
    print(f"  {i}. {node.metadata['file_name']} (score: {node.score:.2f})")
```

**Output:**
```
============================================================
QUERY: Summarize YOLO algorithm
============================================================
RESPONSE:
YOLO is a single-stage object detection algorithm that frames
detection as a regression problem. It divides the input image
into an SxS grid and predicts bounding boxes and class 
probabilities for each grid cell. This allows real-time 
detection at 45+ FPS on modern GPUs.
============================================================
SOURCES:
  1. yolo_paper.pdf (score: 0.89)
  2. yolo_paper.pdf (score: 0.84)
============================================================
```

---

### Example 7: Advanced Query Customization

**Custom prompt template:**

```python
from llama_index.prompts import PromptTemplate

# Custom system prompt
qa_prompt_template = PromptTemplate(
    "You are a helpful AI assistant specializing in machine learning.\n"
    "Context information is below:\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Given the context, answer the question: {query_str}\n"
    "If the context doesn't contain relevant information, say so clearly.\n"
)

# Apply custom prompt
query_engine = index.as_query_engine(
    text_qa_template=qa_prompt_template
)

response = query_engine.query("Explain embeddings")
print(response.response)
```

**Streaming responses (real-time):**

```python
# Enable streaming for long responses
query_engine = index.as_query_engine(streaming=True)

response = query_engine.query("Explain neural networks in detail")

# Stream response word-by-word
print("Response: ", end="", flush=True)
for text in response.response_gen:
    print(text, end="", flush=True)
print()

# Output (appears progressively):
# Response: Neural networks are computational models inspired by...
```

**Multi-query (ask multiple questions):**

```python
queries = [
    "What is LlamaIndex used for?",
    "How does YOLO work?",
    "What are the benefits of RAG?"
]

for query in queries:
    response = query_engine.query(query)
    print(f"\n❓ {query}")
    print(f"💬 {response.response[:200]}...")  # First 200 chars
```

---

## Trade-offs & Pitfalls

### Decision Matrix 1: LlamaIndex vs. LangChain

| Feature | LlamaIndex | LangChain | Winner |
|---------|------------|-----------|--------|
| **Document Loading** | SimpleDirectoryReader (1 line) | Format-specific loaders (5+ lines) | LlamaIndex ✅ |
| **Local Storage** | Built-in (no setup) | Requires external DB | LlamaIndex ✅ |
| **RAG Performance** | Optimized query engines | Generic chains | LlamaIndex ✅ |
| **Agent Support** | Basic | Advanced (tools, planning) | LangChain ✅ |
| **Learning Curve** | Moderate | Steep | LlamaIndex ✅ |
| **Customization** | Good | Excellent | LangChain ✅ |
| **Community Size** | Growing | Larger | LangChain ✅ |
| **Best For** | RAG applications | Agent-based workflows | Context-dependent |

**Decision rule:**
- Choose **LlamaIndex** if: Building document Q&A, knowledge bases, or RAG apps
- Choose **LangChain** if: Need agents, tools, or complex multi-step workflows
- Use **both**: LlamaIndex for data, LangChain for orchestration (compatible!)

---

### Common Pitfall 1: Default Embedding Model Requires OpenAI

**Problem**: LlamaIndex defaults to OpenAI embeddings (requires API key).

**Error message:**
```
AuthenticationError: No API key provided. Set OPENAI_API_KEY environment variable.
```

**Cause**: Forgot to specify alternative embedding model.

**Solution: Always specify Hugging Face embeddings**

```python
# ❌ This fails without OpenAI key
service_context = ServiceContext.from_defaults(
    llm=llm
    # embed_model defaults to OpenAI! ❌
)

# ✅ Explicitly specify Hugging Face
from llama_index.embeddings import HuggingFaceEmbedding

embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

service_context = ServiceContext.from_defaults(
    llm=llm,
    embed_model=embed_model  # ✅ Free local embeddings
)
```

---

### Common Pitfall 2: Chunk Size Too Large for LLM Context

**Problem**: Chunks exceed LLM's context window, causing errors.

**Error message:**
```
InvalidRequestError: This model's maximum context length is 8192 tokens, however you 
requested 9500 tokens.
```

**Cause**: `chunk_size` + prompt overhead exceeds model limit.

**LLM context limits:**

| Model | Context Window | Safe Chunk Size |
|-------|----------------|-----------------|
| GPT-3.5-Turbo | 4,096 tokens | 512-1024 ✅ |
| GPT-4 | 8,192 tokens | 1024-2048 ✅ |
| Google PaLM 2 | 8,096 tokens | 1024-2048 ✅ |
| Claude 2 | 100,000 tokens | 2048-4096 ✅ |

**Solution: Adjust chunk size**

```python
# ❌ Too large for GPT-3.5
service_context = ServiceContext.from_defaults(
    llm=llm,
    chunk_size=2048,  # Exceeds 4K limit with prompt
    embed_model=embed_model
)

# ✅ Safe for GPT-3.5
service_context = ServiceContext.from_defaults(
    llm=llm,
    chunk_size=512,   # Leaves room for prompt (4K total)
    embed_model=embed_model
)
```

**Rule of thumb**: `chunk_size` ≤ (context_window × 0.5)

---

### Common Pitfall 3: Forgetting to Persist Index

**Problem**: Rebuilding index every run wastes time and API calls.

**Symptom**: 5-minute startup time on every run.

**Cause**: Not saving index to disk.

**Bad practice:**

```python
# ❌ Rebuilds index every time (slow!)
documents = SimpleDirectoryReader("./data").load_data()
index = VectorStoreIndex.from_documents(documents)  # Re-embeds everything

query_engine = index.as_query_engine()
response = query_engine.query("What is LlamaIndex?")
```

**Best practice:**

```python
import os
from llama_index import StorageContext, load_index_from_storage

# ✅ Build once, load thereafter
if os.path.exists("./storage"):
    # Load existing index (fast)
    storage_context = StorageContext.from_defaults(persist_dir="./storage")
    index = load_index_from_storage(storage_context)
    print("✅ Loaded index from storage")
else:
    # Build new index (slow, first time only)
    documents = SimpleDirectoryReader("./data").load_data()
    index = VectorStoreIndex.from_documents(documents)
    index.storage_context.persist()
    print("✅ Built and saved index")

query_engine = index.as_query_engine()
```

**Speed comparison:**

| Operation | Time |
|-----------|------|
| Build index (first run) | 5 minutes |
| Load index (subsequent runs) | 2 seconds ✅ |

---

### Common Pitfall 4: Low-Quality Responses (Insufficient Context)

**Problem**: Responses lack detail or miss relevant information.

**Cause**: Retrieving too few chunks (`similarity_top_k` too low).

**Default behavior:**

```python
# Default: retrieves only 2 chunks
query_engine = index.as_query_engine()  # similarity_top_k=2

response = query_engine.query("Explain LlamaIndex features")
print(response.response)

# Output (incomplete):
# LlamaIndex provides data connectors and indexes.
```

**Solution: Increase retrieved chunks**

```python
# ✅ Retrieve more context
query_engine = index.as_query_engine(
    similarity_top_k=5  # Retrieve 5 most relevant chunks
)

response = query_engine.query("Explain LlamaIndex features")
print(response.response)

# Output (comprehensive):
# LlamaIndex provides:
# 1. Data connectors for PDFs, APIs, databases
# 2. Multiple index types (vector, tree, keyword)
# 3. Advanced query engines with sub-question decomposition
# 4. Built-in local storage
# 5. Production features like caching and streaming
```

**Trade-off:**
- Higher `similarity_top_k` → Better context → Slower queries
- Recommended: 3-5 for most applications

---

### Common Pitfall 5: Memory Issues with Large Document Collections

**Problem**: Loading entire index into memory crashes application.

**Error:**
```
MemoryError: Unable to allocate 4.2 GB for array
```

**Cause**: Local storage loads all vectors into RAM.

**Limits by document count:**

| Documents | Vectors | Memory (384-dim) | Status |
|-----------|---------|------------------|--------|
| 100 | ~500 | ~1 MB | ✅ No problem |
| 1,000 | ~5,000 | ~10 MB | ✅ Fine |
| 10,000 | ~50,000 | ~100 MB | ✅ OK |
| 50,000 | ~250,000 | ~500 MB | ⚠️ Slow queries |
| 100,000+ | 500,000+ | 1+ GB | ❌ Use external DB |

**Solution 1: Switch to external vector database**

```python
from llama_index.vector_stores import ChromaVectorStore
import chromadb

# Use ChromaDB (self-hosted, free)
chroma_client = chromadb.Client()
chroma_collection = chroma_client.create_collection("my_docs")

vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

# Build index with external storage
index = VectorStoreIndex.from_documents(
    documents,
    storage_context=storage_context
)

# Now supports millions of documents!
```

**Solution 2: Batch processing**

```python
# Process documents in batches
batch_size = 1000

for i in range(0, len(documents), batch_size):
    batch = documents[i:i+batch_size]
    
    # Create/update index with batch
    if i == 0:
        index = VectorStoreIndex.from_documents(batch)
    else:
        index.insert_nodes(batch)
    
    print(f"Processed {i+len(batch)} / {len(documents)}")
```

---

### Common Pitfall 6: Mixing Document Formats Without Testing

**Problem**: Some formats parse poorly, producing garbled text.

**Symptom**: Query responses contain random characters or table fragments.

**Cause**: Format-specific parsing issues (especially PDFs with complex layouts).

**Example (bad PDF parse):**
```
Retrieved text: "L l a m a I n d e x  is a  f r a m e w o r k | Table Header | 
Row 1 | Row 2 | ..."
```

**Solution: Inspect parsed documents**

```python
documents = SimpleDirectoryReader("./data").load_data()

# Verify each document
for doc in documents:
    print(f"\n{'='*60}")
    print(f"File: {doc.metadata['file_name']}")
    print(f"Length: {len(doc.text)} chars")
    print(f"Preview:\n{doc.text[:500]}")
    
    # Check for issues
    if len(doc.text) < 100:
        print("⚠️ WARNING: Document too short (parsing issue?)")
    if doc.text.count("�") > 10:
        print("⚠️ WARNING: Many replacement characters (encoding issue?)")
```

**Fix: Use specialized loaders for problematic formats**

```python
from llama_index.readers import PDFReader

# Advanced PDF parser (better than SimpleDirectoryReader for complex PDFs)
pdf_reader = PDFReader()
pdf_documents = pdf_reader.load_data("./data/complex_document.pdf")
```

---

## Mental Models

### Analogy 1: LlamaIndex as Library Card Catalog

**Concept**: LlamaIndex organizes knowledge like a library catalog system.

**Library components:**
- **Books** (documents)
- **Card catalog** (vector index)
- **Librarian** (query engine)
- **Dewey Decimal System** (embeddings)

**How it works:**

1. **Adding books** (ingestion):
   - Librarian reads each book
   - Assigns catalog number (embedding)
   - Files card in catalog (stores vector)

2. **Finding books** (query):
   - Patron asks question ("books on machine learning")
   - Librarian searches catalog (similarity search)
   - Retrieves relevant books (top-k chunks)
   - Summarizes for patron (LLM synthesis)

**Key insight**: Just as you don't read every book to answer a question, LlamaIndex doesn't process every document—it uses embeddings to find relevant sections first.

---

### Analogy 2: SimpleDirectoryReader as Universal File Opener

**Concept**: SimpleDirectoryReader is like Windows File Explorer's "Open With" that auto-detects formats.

**Traditional approach (LangChain):**
- PDF? Use PDF reader
- DOCX? Use DOCX reader
- TXT? Use TXT reader
- (Repeat for each format)

**SimpleDirectoryReader approach:**
- Right-click folder → Open
- Auto-detects all formats
- Returns unified document list

**Why it matters**: Saves 10+ lines of format-handling code. Focus on building features, not file parsing.

---

### Analogy 3: ServiceContext as Restaurant Recipe Book

**Concept**: ServiceContext is the master recipe book for your RAG application.

**Components:**
- **LLM** = Head chef (final dish preparation)
- **Embed model** = Sous chef (ingredient prep)
- **Chunk size** = Portion size per plate
- **Chunk overlap** = Shared ingredients between courses

**Using the recipe book:**
```python
# Define recipe once
service_context = ServiceContext.from_defaults(
    llm=head_chef,
    embed_model=sous_chef,
    chunk_size=portion_size,
    chunk_overlap=shared_ingredients
)

# All dishes (indexes) follow same recipe
appetizer_index = VectorStoreIndex.from_documents(appetizers, service_context=service_context)
main_course_index = VectorStoreIndex.from_documents(mains, service_context=service_context)
dessert_index = VectorStoreIndex.from_documents(desserts, service_context=service_context)
```

**Benefit**: Change recipe once (e.g., upgrade head chef to Michelin-star LLM), all dishes improve!

---

### Analogy 4: Query Engine as Personal Research Assistant

**Concept**: Query engine is a research assistant who finds and summarizes information.

**Your request**: "Write a report on quantum computing"

**Assistant's workflow:**
1. **Search library** (similarity search on index)
2. **Pull relevant books** (retrieve top-k chunks)
3. **Read and highlight** (extract key passages)
4. **Write summary** (LLM synthesizes response)
5. **Cite sources** (return metadata)

**What assistant doesn't do:**
- ❌ Make up facts (hallucinates less than base LLM)
- ❌ Search the internet (only searches your documents)
- ❌ Provide opinions (synthesizes from sources)

**Key insight**: Query engine is constrained by your knowledge base (garbage in, garbage out).

---

### Analogy 5: Local Storage as Personal Filing Cabinet

**Concept**: Local storage is your personal filing cabinet; external DBs are warehouses.

**Filing cabinet (local storage):**
- ✅ Instant access (open drawer, grab file)
- ✅ Private (locked in your office)
- ✅ Free (no rental fees)
- ❌ Limited capacity (4-drawer cabinet ~10K documents)
- ❌ Single user (you can't both open it)

**Warehouse (Pinecone/Weaviate):**
- ✅ Unlimited capacity (millions of documents)
- ✅ Multi-user (team can access simultaneously)
- ✅ Durability (backed up, redundant)
- ❌ Slower access (drive to warehouse)
- ❌ Costs money (monthly rental)

**Decision guide:**
- Personal project → Filing cabinet
- Startup MVP → Filing cabinet (free!)
- Growing company → Warehouse
- Enterprise → Warehouse

---

### Analogy 6: Chunk Overlap as Puzzle Pieces

**Concept**: Chunk overlap ensures context isn't lost at boundaries.

**No overlap (bad):**
```
Chunk 1: "The transformer architecture revolutionized NLP by introducing"
Chunk 2: "self-attention mechanisms allow parallel processing of sequences"
          ↑ Missing connection!
```

**With overlap (good):**
```
Chunk 1: "The transformer architecture revolutionized NLP by introducing 
          self-attention mechanisms"
Chunk 2: "self-attention mechanisms allow parallel processing of sequences 
          without recurrence"
          ↑ Overlap preserves context
```

**Puzzle analogy:**
- Chunks without overlap = Straight-edge puzzle pieces (hard to connect)
- Chunks with overlap = Interlocking pieces (clear connections)

**Optimal overlap**: 10-20 tokens (enough to preserve meaning, not too wasteful)

---

## Key Takeaways

### Framework Fundamentals

1. **LlamaIndex optimized for RAG**: Purpose-built for connecting data to LLMs (vs. LangChain's general-purpose design).

2. **Three-stage pipeline**: Data Connectors → Indexes → Query Engines (memorize this flow).

3. **SimpleDirectoryReader handles all formats**: One loader for PDF, DOCX, TXT, MD, images (saves 10+ lines of code).

4. **Local storage built-in**: No external database required for <10K documents (zero-config start).

5. **ServiceContext centralizes config**: Define LLM, embeddings, chunking once; reuse everywhere.

### Installation & Setup

6. **Core dependencies**: `llama-index`, `pypdf`, `docx2txt`, `google-generativeai`, `sentence-transformers`.

7. **Google PaLM 2 free API**: 8K context, good performance, free tier generous (get key at makersuite.google.com).

8. **Hugging Face embeddings recommended**: Use `all-MiniLM-L6-v2` for free, local embeddings (384 dimensions).

9. **Always specify embed_model**: Default is OpenAI (requires API key); avoid surprise errors.

10. **Data directory structure**: Create `./data/` for documents, `./storage/` for index persistence.

### Document Loading

11. **Load all formats automatically**: `SimpleDirectoryReader("./data").load_data()` handles mixed formats.

12. **Recursive loading supported**: Set `recursive=True` for subdirectories.

13. **Metadata preserved**: File name, path, type automatically stored in `doc.metadata`.

14. **Document structure**: Each doc has `text`, `metadata`, `id_` fields.

15. **Verify parsing quality**: Check `len(doc.text)` and preview before indexing (catch garbled PDFs).

### Index Creation

16. **VectorStoreIndex most common**: Use for 90% of RAG applications (semantic search).

17. **Chunk size matters**: Default 1024 tokens; adjust based on LLM context (512 for GPT-3.5, 2048 for Claude).

18. **Chunk overlap preserves context**: Default 20 tokens; increase for complex documents.

19. **Index creation is slow**: Embedding 1K documents takes ~5 minutes (show progress with `show_progress=True`).

20. **Always persist index**: `index.storage_context.persist()` saves to disk (avoid rebuilding).

### Query Engines

21. **Query engine from index**: `query_engine = index.as_query_engine()` creates retriever.

22. **Default retrieves 2 chunks**: Increase `similarity_top_k` to 5 for better context.

23. **Responses include sources**: Access via `response.source_nodes` for citations.

24. **Streaming supported**: Set `streaming=True` for real-time responses (better UX).

25. **Custom prompts possible**: Override default template via `text_qa_template`.

### Storage & Persistence

26. **Three storage files**: `docstore.json` (texts), `vector_store.json` (embeddings), `index_store.json` (metadata).

27. **Load index faster**: `load_index_from_storage()` takes seconds vs. minutes to rebuild.

28. **Version control friendly**: Commit `./storage/` to Git for team sharing.

29. **External DBs for scale**: Switch to ChromaDB/Pinecone for >50K documents.

30. **Memory footprint**: ~10MB per 1K documents in local storage (monitor for large collections).

### Performance Optimization

31. **Embedding dimensions**: 384 (MiniLM) sufficient for most tasks; 768 (MPNet) for higher accuracy.

32. **Batch processing for large datasets**: Process 1K docs at a time to avoid memory issues.

33. **Caching reduces cost**: Embed once, query infinitely (store embeddings persistently).

34. **Parallel queries possible**: Query engine thread-safe for concurrent requests.

35. **Response time**: ~1-3 seconds per query (depends on top-k and LLM speed).

### Error Prevention

36. **Check API keys first**: Set `GOOGLE_API_KEY` before initializing PaLM.

37. **Monitor chunk size vs. context**: Ensure `chunk_size` + prompt < model's context window.

38. **Test with single document**: Verify pipeline before processing thousands.

39. **Handle missing storage gracefully**: Check `os.path.exists("./storage")` before loading.

40. **Validate responses**: Check `response.response` not empty before displaying (LLM may refuse out-of-context queries).

---

**Next Steps**: In Chapter 24, we'll build a complete end-to-end medical chatbot using RAG, Flask for web UI, Pinecone for vector storage, and deploy to AWS with CI/CD.
