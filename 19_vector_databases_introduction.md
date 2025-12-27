# Chapter 19: Vector Databases - Storing and Querying High-Dimensional Embeddings at Scale

## 1. Concept Overview: Why Traditional Databases Fail for Unstructured Data

**What Problem Do Vector Databases Solve?**

Traditional relational databases (MySQL, PostgreSQL, SQLite) excel at structured data - CSV files, sales records, user profiles with clear schemas. But over 80-85% of real-world data is **unstructured**: images, videos, text documents, audio files. Vector databases solve the fundamental problem of efficiently storing, indexing, and searching these high-dimensional representations.

**The Manual Labeling Trap:**

Imagine storing dog images in a traditional database. You must manually create schema:

| Animal | Color  | Tags            |
|--------|--------|-----------------|
| Dog    | Golden | Cute, Black Eyes |
| Dog    | Black  | Fluffy, Brown Eyes |

**Problems with this approach:**
1. **Manual labor**: You must label every image individually
2. **Limited expressiveness**: Tags can't capture subtle visual features
3. **Poor similarity search**: Finding "similar" dogs requires exact tag matches
4. **Doesn't scale**: Millions of images = millions of manual labels

**The Vector Database Solution:**

Instead of manual schemas, vector databases:
1. Convert images/text/audio to numerical vectors using embedding models
2. Store vectors with efficient indexing structures
3. Enable semantic similarity search based on vector distance
4. Scale to billions of vectors with sub-second query times

Vector databases are the **storage layer** for AI systems - they hold the numerical representations that make semantic search, recommendation systems, and RAG architectures possible.

## 2. Core Theory: Architecture and Indexing Strategies

### Vector Database Architecture

A vector database consists of three core components:

```
┌─────────────────────────────────────────┐
│  Vector Database                         │
│                                          │
│  ┌────────────────────────────────────┐ │
│  │  1. Embedding Storage               │ │
│  │  - Vectors: [0.23, -0.45, ...]     │ │
│  │  - Metadata: {file: "doc1.txt"}    │ │
│  └────────────────────────────────────┘ │
│                                          │
│  ┌────────────────────────────────────┐ │
│  │  2. Index Structures                │ │
│  │  - HNSW (Hierarchical NSW)         │ │
│  │  - IVF (Inverted File Index)       │ │
│  │  - Product Quantization            │ │
│  └────────────────────────────────────┘ │
│                                          │
│  ┌────────────────────────────────────┐ │
│  │  3. Query Engine                    │ │
│  │  - Similarity Search (cosine/L2)   │ │
│  │  - Filtering & Ranking             │ │
│  │  - Result Aggregation              │ │
│  └────────────────────────────────────┘ │
└─────────────────────────────────────────┘
```

### Distance Metrics Revisited

**1. Euclidean Distance (L2)**
```
distance = √Σ(xᵢ - yᵢ)²
```
- Measures straight-line distance between vectors
- Sensitive to vector magnitude
- Used when absolute position matters

**2. Cosine Similarity** (most common for text)
```
similarity = (A · B) / (||A|| × ||B||)
Range: -1 to +1
```
- Measures angle between vectors
- Ignores magnitude, focuses on direction
- Perfect for normalized text embeddings

**3. Dot Product**
```
similarity = Σ(xᵢ × yᵢ)
```
- Fast to compute
- Combines magnitude and angle
- Used when vector length encodes importance

**4. Manhattan Distance (L1)**
```
distance = Σ|xᵢ - yᵢ|
```
- Sum of absolute differences
- Less sensitive to outliers than Euclidean
- Faster to compute

### The Performance Problem: Brute Force vs Indexing

**Brute Force Search:**
```python
def brute_force_search(query_vector, all_vectors):
    """Compare query against ALL vectors - slow!"""
    results = []
    for vector in all_vectors:  # O(n) comparisons
        distance = compute_distance(query_vector, vector)
        results.append((distance, vector))
    return sorted(results)[:k]  # Return top-k

# With 1 million vectors, 1536 dimensions:
# 1,000,000 comparisons × 1536 multiplications = 1.5 BILLION operations!
```

**The Indexing Solution:**

Vector indexes organize data to avoid comparing against every single vector:

```
Without Index:
Query → [v1, v2, v3, ..., v₁₀₀₀₀₀₀] → Compare all 1M vectors

With Index (HNSW):
Query → [Cluster A (1000 vectors)] → Compare only relevant cluster
```

### Major Index Types

**1. HNSW (Hierarchical Navigable Small World)**
- **Algorithm**: Multi-layer graph structure
- **Search complexity**: O(log n)
- **Accuracy**: 95-99% recall
- **Use case**: High accuracy requirements (e.g., medical imaging)

**How HNSW Works:**
```
Layer 2:  [Entry] → [Node1] → [Node2]     (Few long-range connections)
Layer 1:  [N1] → [N2] → [N3] → [N4]       (More connections)
Layer 0:  [N1][N2][N3][N4][N5][N6][N7][N8] (All vectors, dense connections)

Search Process:
1. Start at top layer (entry point)
2. Navigate to nearest neighbor at that layer
3. Drop down to next layer
4. Repeat until bottom layer
5. Return nearest neighbors
```

**2. IVF (Inverted File Index)**
- **Algorithm**: K-means clustering
- **Search complexity**: O(√n)
- **Accuracy**: 90-95% recall
- **Use case**: Balance between speed and accuracy

**How IVF Works:**
```
Step 1: Cluster all vectors into N groups
Cluster 1: [v1, v5, v12, v45, ...]  (Centroids close together)
Cluster 2: [v2, v8, v19, v33, ...]
Cluster N: [v3, v9, v14, v51, ...]

Step 2: Query process
Query → Find nearest centroid(s) → Search only those clusters

Example:
- 1M vectors, 100 clusters
- Search 10 clusters instead of all data
- Compare against 100K vectors instead of 1M (10x speedup!)
```

**3. Product Quantization (PQ)**
- **Algorithm**: Vector compression + fast distance approximation
- **Search complexity**: O(n) but with compressed representations
- **Accuracy**: 85-90% recall
- **Use case**: Memory-constrained environments

**How PQ Works:**
```
Original vector (1536 dims, 6KB):
[0.23, -0.45, 0.67, ..., 0.91]

Compressed vector (1536 dims → 192 bytes):
Divide into 8 subvectors (192 dims each)
Quantize each subvector to 1 byte (256 possible values)

Result: 32x compression with ~90% accuracy
```

### Index Performance Comparison

| Index Type | Speed | Accuracy | Memory | Best For |
|-----------|-------|----------|--------|----------|
| **HNSW** | Very Fast | 95-99% | High | Production systems |
| **IVF** | Fast | 90-95% | Medium | Balanced workloads |
| **Flat (Brute Force)** | Slow | 100% | Low | Small datasets (<10K) |
| **PQ** | Medium | 85-90% | Very Low | Embedded systems |
| **IVF+PQ** | Fast | 90-95% | Low | Large-scale (billions) |

## 3. Practical Examples: Building with Vector Databases

### Example 1: ChromaDB Local Setup (Python + LangChain)

```python
# Installation
!pip install chromadb langchain openai tiktoken

# Setup
import os
from langchain.vectorstores import Chroma
from langchain.embeddings import OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import TextLoader

# Set OpenAI API key
os.environ["OPENAI_API_KEY"] = "sk-..."

# Load documents
loader = TextLoader("articles/generative_ai.txt")
documents = loader.load()

print(f"Loaded {len(documents)} documents")

# Split into chunks (respecting LLM context limits)
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,        # Max 1000 characters per chunk
    chunk_overlap=200       # 200 character overlap for context
)
chunks = text_splitter.split_documents(documents)

print(f"Created {len(chunks)} chunks")

# Initialize embedding model
embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")

# Create vector database
vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"  # Local storage
)

# Persist to disk
vector_db.persist()

print("Vector database created and persisted!")
```

### Example 2: Similarity Search

```python
# Load existing database
vector_db = Chroma(
    persist_directory="./chroma_db",
    embedding_function=OpenAIEmbeddings()
)

# Query 1: Basic similarity search
query = "How much money did Microsoft raise?"
results = vector_db.similarity_search(query, k=4)  # Top 4 results

for i, doc in enumerate(results, 1):
    print(f"\n--- Result {i} ---")
    print(doc.page_content[:200])  # First 200 chars
    print(f"Source: {doc.metadata['source']}")

# Output:
# --- Result 1 ---
# Microsoft raised approximately $10 billion in their recent funding round...
# Source: articles/microsoft_funding.txt
```

### Example 3: Semantic Search with Metadata Filtering

```python
# Add documents with rich metadata
from langchain.docstore.document import Document

docs_with_metadata = [
    Document(
        page_content="GPT-4 is a large language model...",
        metadata={"topic": "AI", "date": "2024-01", "author": "OpenAI"}
    ),
    Document(
        page_content="Vector databases enable semantic search...",
        metadata={"topic": "databases", "date": "2024-02", "author": "ChromaDB"}
    ),
]

# Create database with metadata
vector_db = Chroma.from_documents(
    documents=docs_with_metadata,
    embedding=OpenAIEmbeddings(),
    persist_directory="./chroma_metadata"
)

# Query with metadata filter
results = vector_db.similarity_search(
    "AI models",
    k=5,
    filter={"topic": "AI"}  # Only search AI-related documents
)

print(f"Found {len(results)} AI documents")
```

### Example 4: Retrieval-Augmented Generation (RAG) Pipeline

```python
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI

# Setup retriever
retriever = vector_db.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 2}  # Return top 2 most similar chunks
)

# Create QA chain
qa_chain = RetrievalQA.from_chain_type(
    llm=OpenAI(model="gpt-3.5-turbo"),
    chain_type="stuff",  # "stuff" = insert docs into prompt
    retriever=retriever,
    return_source_documents=True
)

# Ask question
query = "What is the capital of France?"
response = qa_chain({"query": query})

print(f"Question: {query}")
print(f"Answer: {response['result']}")
print(f"\nSources:")
for doc in response['source_documents']:
    print(f"  - {doc.metadata['source']}")

# Output:
# Question: What is the capital of France?
# Answer: The capital of France is Paris, known for the Eiffel Tower...
# Sources:
#   - articles/france_geography.txt
#   - articles/european_capitals.txt
```

### Example 5: Chunking Strategies for Long Documents

```python
# Strategy 1: Fixed-size chunks with overlap
from langchain.text_splitter import CharacterTextSplitter

splitter = CharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separator="\n\n"  # Split on paragraphs
)

# Strategy 2: Recursive splitting (preserves structure)
from langchain.text_splitter import RecursiveCharacterTextSplitter

recursive_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", " ", ""]  # Try splits in order
)

# Strategy 3: Token-based (respects LLM token limits)
from langchain.text_splitter import TokenTextSplitter

token_splitter = TokenTextSplitter(
    chunk_size=500,  # 500 tokens (not characters!)
    chunk_overlap=50
)

# Example: Long article splitting
long_article = open("20_page_article.txt").read()

chunks_fixed = splitter.split_text(long_article)
chunks_recursive = recursive_splitter.split_text(long_article)
chunks_token = token_splitter.split_text(long_article)

print(f"Fixed-size: {len(chunks_fixed)} chunks")      # 45 chunks
print(f"Recursive: {len(chunks_recursive)} chunks")   # 42 chunks (better structure)
print(f"Token-based: {len(chunks_token)} chunks")     # 38 chunks (exact tokens)
```

### Example 6: Pinecone Cloud Vector Database

```python
import pinecone
from langchain.vectorstores import Pinecone

# Initialize Pinecone
pinecone.init(
    api_key="your-pinecone-api-key",
    environment="us-west1-gcp"
)

# Create index
index_name = "langchain-docs"
if index_name not in pinecone.list_indexes():
    pinecone.create_index(
        name=index_name,
        dimension=1536,  # OpenAI ada-002 dimensions
        metric="cosine"  # Cosine similarity
    )

# Create vector store
vector_store = Pinecone.from_documents(
    documents=chunks,
    embedding=OpenAIEmbeddings(),
    index_name=index_name
)

# Query (same API as ChromaDB!)
results = vector_store.similarity_search("AI models", k=3)

print(f"Found {len(results)} results in Pinecone cloud")
```

### Example 7: Weaviate with Hybrid Search

```python
import weaviate
from langchain.vectorstores import Weaviate

# Connect to Weaviate
client = weaviate.Client(
    url="http://localhost:8080",
    additional_headers={"X-OpenAI-Api-Key": os.getenv("OPENAI_API_KEY")}
)

# Create schema
schema = {
    "classes": [{
        "class": "Document",
        "vectorizer": "text2vec-openai",
        "properties": [
            {"name": "content", "dataType": ["text"]},
            {"name": "source", "dataType": ["string"]},
        ]
    }]
}

client.schema.create(schema)

# Add documents
vector_store = Weaviate(
    client=client,
    index_name="Document",
    text_key="content",
    embedding=OpenAIEmbeddings()
)

# Hybrid search (vector + keyword)
results = vector_store.similarity_search(
    "machine learning",
    k=5,
    alpha=0.5  # 0=pure keyword, 1=pure vector, 0.5=balanced
)
```

## 4. Trade-offs & Pitfalls: Vector Database Selection and Usage

### Decision Matrix: Choosing a Vector Database

| Database | Type | Best For | Pricing | Scale |
|----------|------|----------|---------|-------|
| **ChromaDB** | Local | Development, prototyping | Free | <1M vectors |
| **Pinecone** | Cloud | Production, managed | $70+/month | Billions |
| **Weaviate** | Self-hosted/Cloud | GraphQL APIs, hybrid search | Free (self)/paid | Billions |
| **Qdrant** | Self-hosted/Cloud | High performance, filtering | Free (self)/paid | Billions |
| **Milvus** | Self-hosted | Large scale, k8s | Free | Billions |
| **FAISS** | Library | Research, benchmarks | Free | Millions |

### Common Pitfall 1: Wrong Index Type for Use Case

**Problem**: Using flat index for millions of vectors.

```python
# ❌ WRONG: Flat index with 10M vectors
vector_db = Chroma.from_documents(
    documents=millions_of_docs,  # 10M documents
    embedding=embeddings,
    # No index configuration - defaults to flat/brute-force
)

# Query takes 30+ seconds for 10M vectors!
results = vector_db.similarity_search("query")
```

**Solution**: Use approximate indexes for large datasets.

```python
# ✅ CORRECT: HNSW index for fast approximate search
import chromadb
from chromadb.config import Settings

client = chromadb.Client(Settings(
    chroma_db_impl="duckdb+parquet",
    persist_directory="./chroma_indexed"
))

collection = client.create_collection(
    name="large_docs",
    metadata={"hnsw:space": "cosine"}  # HNSW with cosine
)

# Query takes <100ms for 10M vectors!
```

### Common Pitfall 2: Not Chunking Documents Properly

**Problem**: Chunks too large exceed LLM context windows.

```python
# ❌ WRONG: 10,000 character chunks
splitter = CharacterTextSplitter(chunk_size=10000, chunk_overlap=0)
chunks = splitter.split_documents(docs)

# GPT-3.5-turbo context limit: 4,097 tokens (~16,000 chars)
# 10,000 char chunks = ~2,500 tokens ✓ (fits)
# But: Large chunks reduce retrieval precision!
```

**Solution**: Optimal chunk size = 500-1000 tokens.

```python
# ✅ CORRECT: Balanced chunking
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,     # ~250 tokens
    chunk_overlap=200,   # ~50 tokens overlap
    length_function=len,
    separators=["\n\n", "\n", " ", ""]
)

# Benefits:
# - Fits in LLM context (250 tokens << 4097 limit)
# - High retrieval precision (specific chunks)
# - Overlap preserves context across boundaries
```

### Common Pitfall 3: Ignoring Metadata for Filtering

**Problem**: Searching all documents when only subset is relevant.

```python
# ❌ WRONG: Searching entire database
results = vector_db.similarity_search(
    "Q4 2023 revenue",
    k=10
)
# Returns results from all years (2020, 2021, 2022, 2023, 2024)
```

**Solution**: Add metadata filters.

```python
# ✅ CORRECT: Metadata-filtered search
results = vector_db.similarity_search(
    "Q4 2023 revenue",
    k=10,
    filter={"year": "2023", "quarter": "Q4"}  # Only 2023 Q4 docs
)

# 10x faster + more relevant results
```

### Common Pitfall 4: Not Monitoring Vector Database Costs

**Problem**: Embedding generation costs spiral out of control.

```python
# ❌ WRONG: Re-embedding same documents repeatedly
for doc in all_documents:  # 1M documents
    embedding = openai.Embedding.create(
        model="text-embedding-ada-002",
        input=doc.text
    )
    vector_db.add(embedding)

# Cost: 1M docs × $0.0001/1K tokens = $100+ per run!
```

**Solution**: Cache embeddings, use batch processing.

```python
# ✅ CORRECT: Batch and cache
import hashlib
import json

# Check if embeddings exist
cache_file = "embeddings_cache.json"
if os.path.exists(cache_file):
    cached = json.load(open(cache_file))
else:
    cached = {}

new_embeddings = []
for doc in all_documents:
    doc_hash = hashlib.md5(doc.text.encode()).hexdigest()
    
    if doc_hash in cached:
        embedding = cached[doc_hash]  # Use cache
    else:
        # Batch API call (up to 100 docs at once)
        embedding = openai.Embedding.create(...)
        cached[doc_hash] = embedding
    
    new_embeddings.append(embedding)

# Save cache
json.dump(cached, open(cache_file, "w"))

# Cost: Only new/changed documents are embedded!
```

### Common Pitfall 5: Not Tuning Retrieval Parameters

**Problem**: Default k=4 returns too few/many results.

```python
# ❌ WRONG: Hardcoded k=4 for all queries
retriever = vector_db.as_retriever(search_kwargs={"k": 4})

# Simple question: "What is AI?" → 4 chunks (overkill)
# Complex question: "Compare RAG vs fine-tuning" → 4 chunks (too few)
```

**Solution**: Dynamic k based on query complexity.

```python
# ✅ CORRECT: Query-adaptive retrieval
def adaptive_retrieval(query, vector_db):
    """Adjust k based on query complexity."""
    query_length = len(query.split())
    
    if query_length < 5:  # Simple question
        k = 2
    elif query_length < 15:  # Medium complexity
        k = 4
    else:  # Complex multi-part question
        k = 8
    
    return vector_db.similarity_search(query, k=k)

# Balanced: Simple queries get concise answers, complex ones get depth
```

## 5. Mental Models: Understanding Vector Databases Intuitively

### Mental Model 1: Library Card Catalog (Traditional vs Vector)

**Traditional Library (SQL Database):**
```
Dewey Decimal: 516.3 → Trigonometry books
Problem: Must know exact classification
Can't find "books about angles" without knowing it's 516.3
```

**Vector Database Library:**
```
Query: "books about angles"
Vector DB: Finds Trigonometry (516.3), Geometry (516.2), Physics/Angles (531.1)
How: Converts query to vector, finds similar book vectors by distance
```

Vector databases let you search by **meaning**, not by pre-assigned categories.

### Mental Model 2: Social Network Distance

**Analogy**: Vector distance = social connection strength.

```
Close friends (distance < 0.1):
- You → Best Friend
- High similarity, frequent interaction

Acquaintances (distance 0.3-0.5):
- You → College Classmate
- Some similarity, occasional contact

Strangers (distance > 0.8):
- You → Random Person
- No similarity, no connection
```

In vector space:
- "King" → "Queen" (distance 0.08): Close concepts
- "King" → "Man" (distance 0.32): Related concepts
- "King" → "Banana" (distance 0.91): Unrelated concepts

### Mental Model 3: GPS Navigation with Indexes

**Without Index (Brute Force):**
```
"Find nearest coffee shop"
→ Check distance to ALL 10,000 locations
→ 10 seconds
```

**With Index (HNSW):**
```
"Find nearest coffee shop"
→ Check neighborhood cluster (50 locations)
→ 0.1 seconds (100x faster!)
```

Indexes are like **neighborhood maps** - you don't check every house in the city, only the relevant neighborhoods.

### Mental Model 4: Compression Algorithm Trade-offs

**Analogy**: Vector quantization = image compression.

```
Original (Lossless):
- 1536 dimensions × 4 bytes = 6 KB per vector
- 100% accuracy
- 1 million vectors = 6 GB

Product Quantization (Lossy):
- 192 bytes per vector (32x compression)
- 90% accuracy  
- 1 million vectors = 192 MB (31x smaller!)
```

Just as JPEG trades file size for slight quality loss, quantized indexes trade accuracy for massive storage savings.

### Mental Model 5: Hierarchical Organization (HNSW)

**Analogy**: Corporate hierarchy.

```
CEO (Layer 3):
└── VPs (Layer 2):
    └── Directors (Layer 1):
        └── Employees (Layer 0): [All vectors]

Finding someone:
1. Start at CEO (knows all VPs)
2. Ask relevant VP (narrows to department)
3. Ask relevant Director (narrows to team)
4. Find exact employee (nearest vector)

Result: O(log n) instead of O(n)
```

HNSW navigates vector space like climbing down a corporate ladder - each level narrows the search space.

### Mental Model 6: Semantic Search as Conceptual Magnet

**Analogy**: Query vector is a magnet attracting similar vectors.

```
Query: "machine learning"
Vector: [0.23, -0.45, 0.67, ...]

Attracted (strong magnetic field):
- "deep learning" (distance 0.12)
- "neural networks" (distance 0.19)
- "AI models" (distance 0.24)

Repelled (weak/no magnetic field):
- "cooking recipes" (distance 0.87)
- "car engines" (distance 0.93)
```

Closer vectors = stronger attraction = higher semantic similarity.

## 6. Key Takeaways: Mastering Vector Databases for Production

1. **Vector databases solve the 85% problem**: Over 80-85% of data is unstructured (images, text, audio). Vector databases enable semantic search across this data by storing numerical embeddings.

2. **Indexes are non-negotiable at scale**: Brute force search takes O(n) time. For 1M+ vectors, use HNSW (best accuracy), IVF (balanced), or PQ (memory-efficient) indexes.

3. **ChromaDB for local, Pinecone/Weaviate for production**: ChromaDB excels for development (<1M vectors). Production systems need managed cloud databases (Pinecone, Weaviate, Qdrant) for billion-scale operations.

4. **Chunk size = 500-1000 tokens**: Too large (>2000 tokens) reduces retrieval precision. Too small (<200 tokens) loses context. Optimal range respects LLM context limits while maintaining semantic coherence.

5. **Chunk overlap prevents context loss**: 200-character overlap ensures sentences aren't cut mid-thought. Critical for maintaining semantic continuity across chunk boundaries.

6. **Cosine similarity dominates text embeddings**: Direction matters more than magnitude for semantic comparison. Use cosine for text, Euclidean for vision tasks, dot product for hybrid scenarios.

7. **Metadata filtering is 10x faster**: Instead of searching all 1M documents, filter to relevant subset (e.g., year=2023) first, then semantic search within that subset.

8. **Cache embeddings to save costs**: OpenAI charges $0.0001/1K tokens. Embedding 1M documents repeatedly = $100+ per run. Cache with document hashes to only embed new/changed content.

9. **Index type determines trade-offs**: HNSW = 95-99% accuracy + fast, IVF = 90-95% accuracy + balanced, PQ = 85-90% accuracy + 32x compression. Choose based on accuracy vs speed vs memory requirements.

10. **RAG = Retriever + LLM**: Vector databases retrieve relevant chunks (k=2-4), LLM synthesizes final answer. Never send raw chunks to users - always pass through LLM for coherent responses.

11. **Top-k should be dynamic**: Simple queries need k=2 chunks, complex queries need k=8+. Hardcoding k=4 wastes tokens on simple questions and under-retrieves for complex ones.

12. **Vector databases enable long-term memory**: LLMs have limited context windows (4K-128K tokens). Vector databases store unlimited history, providing relevant context on-demand via semantic search.

13. **Similarity search beats keyword matching**: "automobile accident" matches "car crash" via vectors (0.89 similarity), but keyword search finds zero matches. Semantic understanding unlocks fuzzy matching.

14. **Hybrid search combines best of both**: Weaviate's alpha=0.5 blends vector (semantic) + keyword (exact match) search. Use for queries requiring both conceptual similarity and specific terms.

15. **Vector databases are the foundation for RAG**: Retrieval-Augmented Generation requires: (1) vector DB for semantic search, (2) embedding model for query encoding, (3) LLM for answer synthesis. All three components are essential.
