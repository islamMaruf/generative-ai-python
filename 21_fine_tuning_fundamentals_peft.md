# Chapter 21: Fine-Tuning Fundamentals and PEFT Techniques

## Concept Overview

### The Fine-Tuning Imperative

While base large language models demonstrate remarkable capabilities, they often lack specialization for domain-specific tasks. A Llama 2 model trained on general internet data may struggle with medical terminology, legal jargon, or industry-specific workflows. Fine-tuning bridges this gap by adapting pre-trained models to specialized domains without requiring training from scratch.

However, traditional fine-tuning presents a critical challenge: **resource requirements**. Fine-tuning a 7 billion parameter model in full FP32 precision demands:
- **28GB VRAM** minimum (7B parameters × 4 bytes per FP32 value)
- **High-end GPUs** (A100, V100) costing thousands per month
- **Extensive training time** even for small datasets

This resource barrier makes fine-tuning inaccessible to most practitioners working with consumer hardware or free platforms like Google Colab (15GB VRAM T4 GPUs).

### Enter Parameter-Efficient Fine-Tuning (PEFT)

PEFT techniques solve this problem through three breakthrough innovations:

1. **Quantization**: Reducing model weight precision from 32-bit to 4-bit/8-bit
2. **LoRA (Low-Rank Adaptation)**: Training small adapter matrices instead of full weights
3. **QLoRA (Quantized LoRA)**: Combining quantization with LoRA for maximum efficiency

These methods enable fine-tuning 7B models on free Colab GPUs while maintaining 95%+ of full fine-tuning performance. This chapter explores the mathematical foundations, practical implementations, and decision frameworks for choosing between fine-tuning and RAG approaches.

---

## Core Theory

### Quantization: Precision vs. Memory Trade-offs

#### Neural Network Weight Representation

Neural networks store parameters (weights and biases) as floating-point numbers. A standard transformer layer contains:

**Weight Matrices:**
- $W_1$: First linear projection (e.g., 4096 × 11008 for Llama 2)
- $W_2$: Second linear projection
- $W_3$: Third projection (for MLP layers)

**Bias Vectors:**
- $B_1, B_2$: Additive bias terms

**FP32 (32-bit Full Precision/Single Precision):**
```
Standard format: Sign (1 bit) + Exponent (8 bits) + Mantissa (23 bits)
Example: 1.70890 → 0 01111111 01101010111000010100100
Memory: 4 bytes per parameter
```

For a 7B parameter model:
$$\text{Memory}_{\text{FP32}} = 7 \times 10^9 \times 4 \text{ bytes} = 28 \text{ GB}$$

#### Quantization Process: Reducing Precision

**8-bit Quantization:**
```
Reduced format: Sign (1 bit) + Exponent (4 bits) + Mantissa (3 bits)
Example: 1.70890 → 1.70 (removes least significant digits)
Memory: 1 byte per parameter
```

Memory savings:
$$\text{Memory}_{\text{8-bit}} = 7 \times 10^9 \times 1 \text{ byte} = 7 \text{ GB}$$
**4× reduction** in memory usage

**4-bit Quantization:**
```
Ultra-reduced format: 4 bits total
Example: 1.70890 → 1.7 (aggressive precision loss)
Memory: 0.5 bytes per parameter
```

Memory savings:
$$\text{Memory}_{\text{4-bit}} = 7 \times 10^9 \times 0.5 \text{ bytes} = 3.5 \text{ GB}$$
**8× reduction** in memory usage

#### Information Loss Analysis

Quantization inevitably loses information. The key questions:

1. **How much accuracy degrades?**
   - FP32 → 8-bit: ~0.5% accuracy loss
   - FP32 → 4-bit: ~2-5% accuracy loss (without optimization)

2. **Can we recover performance?**
   - **Answer**: Yes, through LoRA/QLoRA optimization algorithms

**Quantization Formula (Simplified):**
$$Q(x) = \text{round}\left(\frac{x - x_{\min}}{x_{\max} - x_{\min}} \times (2^n - 1)\right)$$

Where:
- $x$: Original FP32 value
- $n$: Target bit precision (4 or 8)
- $x_{\min}, x_{\max}$: Calibration range

**Dequantization** (converting back to FP32 for computation):
$$\hat{x} = \frac{Q(x)}{2^n - 1} \times (x_{\max} - x_{\min}) + x_{\min}$$

---

### LoRA (Low-Rank Adaptation)

#### The Full Fine-Tuning Problem

Traditional fine-tuning updates **all** model weights:

$$W_{\text{new}} = W_{\text{pretrained}} + \Delta W$$

Where $\Delta W$ has the same dimensions as $W$ (e.g., 4096 × 11008). For a 7B model, this requires:
- **Storing** 7B parameters
- **Computing gradients** for 7B parameters  
- **Optimizer states** (Adam requires 2× parameters for momentum/variance)

**Total memory**: $28 \text{ GB (weights)} + 28 \text{ GB (gradients)} + 56 \text{ GB (optimizer)} = 112 \text{ GB}$

Impossible on consumer GPUs!

#### LoRA's Insight: Low-Rank Decomposition

**Key observation**: Weight updates $\Delta W$ have **low intrinsic dimensionality**.

Instead of learning full $\Delta W \in \mathbb{R}^{d \times k}$, decompose:

$$\Delta W = BA$$

Where:
- $B \in \mathbb{R}^{d \times r}$ (down-projection matrix)
- $A \in \mathbb{R}^{r \times k}$ (up-projection matrix)
- $r \ll \min(d, k)$ (rank, typically 4-16)

**Updated forward pass:**
$$h = Wx + \alpha \cdot BAx$$

Where:
- $W$: Frozen pretrained weights (not updated)
- $BA$: Trainable adapter (tiny compared to $W$)
- $\alpha$: Scaling factor

**Memory savings calculation:**

Original parameters: $d \times k = 4096 \times 11008 = 45,088,768$

LoRA parameters: $d \times r + r \times k = 4096 \times 8 + 8 \times 11008 = 120,832$

**Reduction factor**: $\frac{45,088,768}{120,832} \approx 373 \times$ fewer parameters!

#### LoRA Training Dynamics

**Initialization:**
- $A$: Random Gaussian initialization
- $B$: Zeros (ensures $\Delta W = 0$ at start, preserving pretrained model)

**Training:**
```python
# Freeze base model
for param in base_model.parameters():
    param.requires_grad = False

# Train only LoRA adapters
for param in lora_A.parameters():
    param.requires_grad = True
for param in lora_B.parameters():
    param.requires_grad = True
```

**Merging (deployment):**
$$W_{\text{final}} = W_{\text{pretrained}} + BA$$

Merge once after training; inference uses merged weights (no speed penalty).

---

### QLoRA: Quantized Low-Rank Adaptation

QLoRA combines quantization + LoRA for **maximum efficiency**:

**Architecture:**
1. **Load base model** in 4-bit precision (3.5 GB for 7B model)
2. **Add LoRA adapters** in FP32/FP16 (small, <100MB)
3. **Train adapters** with standard FP16/FP32 gradients
4. **Keep base weights frozen** in 4-bit (never dequantized during backprop)

**Forward pass:**
```python
def qlora_forward(x, W_4bit, lora_A, lora_B, alpha):
    # Dequantize base weights to FP16 (on-the-fly)
    W_fp16 = dequantize_4bit_to_fp16(W_4bit)
    
    # Standard forward pass
    base_output = W_fp16 @ x
    lora_output = alpha * lora_B @ lora_A @ x
    
    return base_output + lora_output
```

**Memory breakdown (7B model, rank=8):**
- Base model (4-bit): 3.5 GB
- LoRA adapters (FP32): ~100 MB  
- Gradients (LoRA only): ~100 MB
- Optimizer states (LoRA only): ~200 MB
- Activations (batch_size=1): ~2 GB

**Total: ~6 GB** – fits on free Colab T4 (15GB)!

#### Quantization Methods in QLoRA

**NF4 (NormalFloat4):**
- Custom 4-bit format optimized for neural networks
- Assumes weights follow normal distribution
- Provides better precision for typical weight ranges

**Double Quantization:**
- Quantize the quantization constants themselves
- Saves additional ~0.4 GB for 7B models
- No performance degradation

**BitsAndBytes Library:**
```python
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,              # Use 4-bit quantization
    bnb_4bit_quant_type="nf4",      # NormalFloat4 format
    bnb_4bit_use_double_quant=True, # Double quantization
    bnb_4bit_compute_dtype=torch.float16  # Compute in FP16
)
```

---

### PEFT Library Architecture

The **PEFT (Parameter-Efficient Fine-Tuning)** library by Hugging Face provides a unified interface for all PEFT methods.

**Supported techniques:**
- LoRA (Low-Rank Adaptation)
- Prefix Tuning (learn task-specific prefixes)
- P-Tuning (prompt tuning)
- Adapter Layers (bottleneck architectures)
- IA³ (Infused Adapter by Inhibiting and Amplifying Inner Activations)

**LoRA configuration:**
```python
from peft import LoraConfig, get_peft_model

lora_config = LoraConfig(
    r=8,                        # Rank (4-64 typical)
    lora_alpha=32,              # Scaling: α = 32/r = 4
    target_modules=[            # Which layers to apply LoRA
        "q_proj",               # Query projection
        "k_proj",               # Key projection  
        "v_proj",               # Value projection
        "o_proj"                # Output projection
    ],
    lora_dropout=0.05,          # Dropout for regularization
    bias="none",                # Don't train bias terms
    task_type="CAUSAL_LM"       # Task type
)

# Apply LoRA to base model
model = get_peft_model(base_model, lora_config)
```

**Trainable parameter reduction:**
```python
model.print_trainable_parameters()
# Output: trainable params: 4,194,304 || all params: 6,738,415,616 || trainable%: 0.062%
```

Only 0.06% of parameters trainable!

---

### Fine-Tuning vs. RAG: Decision Framework

| **Criteria** | **Fine-Tuning** | **RAG (Retrieval-Augmented Generation)** |
|--------------|-----------------|------------------------------------------|
| **Use Case** | Model needs to "learn" domain patterns (style, format, reasoning) | Model needs to "reference" specific facts/documents |
| **Example** | Medical diagnosis reasoning, code generation style, legal brief writing | Product documentation Q&A, company handbook lookup |
| **Data Requirements** | 1K-10K examples minimum | Any amount (even 1 document) |
| **Training Time** | 30 min - 2 hours | None (instant deployment) |
| **Update Frequency** | Weeks/months (expensive) | Real-time (just update vector DB) |
| **Cost** | $0 (free Colab) - $50+/hour (cloud GPUs) | $10-100/month (vector DB + LLM API) |
| **Latency** | Fast (single forward pass) | Slower (retrieval + LLM generation) |
| **Accuracy** | Excellent for learned tasks | Excellent for fact-heavy tasks |
| **Hallucination Risk** | Medium (can still hallucinate) | Low (grounded in retrieved docs) |
| **Best For** | Behavior/style adaptation | Knowledge-intensive applications |

**Combination strategy**: Fine-tune for style/reasoning + RAG for facts (best of both worlds)

---

## Practical Examples

### Example 1: Quantization in Action

**Scenario**: Compare model memory usage across precisions.

```python
import torch
from transformers import AutoModelForCausalLM

model_id = "meta-llama/Llama-2-7b-hf"

# FP32 (baseline)
model_fp32 = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float32
)
print(f"FP32 memory: {model_fp32.get_memory_footprint() / 1e9:.2f} GB")
# Output: FP32 memory: 26.42 GB

# FP16 (half precision)
model_fp16 = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float16
)
print(f"FP16 memory: {model_fp16.get_memory_footprint() / 1e9:.2f} GB")
# Output: FP16 memory: 13.21 GB

# 4-bit quantization
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

model_4bit = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config
)
print(f"4-bit memory: {model_4bit.get_memory_footprint() / 1e9:.2f} GB")
# Output: 4-bit memory: 3.89 GB
```

**Result**: 6.8× memory reduction (26.42 GB → 3.89 GB)

---

### Example 2: LoRA Configuration for Different Tasks

**Task 1: Instruction fine-tuning (high rank)**
```python
from peft import LoraConfig

instruction_config = LoraConfig(
    r=16,                       # Higher rank for complex task
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
```

**Task 2: Style transfer (low rank)**
```python
style_config = LoraConfig(
    r=4,                        # Lower rank sufficient
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],  # Only Q/V projections
    lora_dropout=0.1,
    bias="none",
    task_type="CAUSAL_LM"
)
```

**Task 3: Domain-specific Q&A (medium rank)**
```python
qa_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
```

---

### Example 3: Fine-Tuning vs. RAG Performance Comparison

**Scenario**: Medical question answering system

**Setup:**
- Model: Llama 2 7B
- Task: Answer medical questions
- Dataset: 5K medical Q&A pairs

**Approach 1: Fine-tuning with QLoRA**
```python
# Training code (simplified)
from peft import get_peft_model, LoraConfig
from transformers import TrainingArguments, Trainer

lora_config = LoraConfig(r=8, lora_alpha=32, task_type="CAUSAL_LM")
model = get_peft_model(base_model, lora_config)

training_args = TrainingArguments(
    output_dir="./medical-llama2",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    learning_rate=2e-4
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=medical_dataset
)
trainer.train()

# Inference
query = "What is the treatment for Type 2 diabetes?"
response = model.generate(query)
# Output: "First-line treatment includes lifestyle modifications (diet, exercise) 
# and metformin 500mg twice daily. Monitor HbA1c every 3 months..."
```

**Approach 2: RAG with Vector Database**
```python
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA

# Build knowledge base
embeddings = HuggingFaceEmbeddings()
vectorstore = FAISS.from_documents(medical_documents, embeddings)

# Create RAG chain
llm = ChatOpenAI(model="gpt-3.5-turbo")
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(k=3)
)

# Inference
query = "What is the treatment for Type 2 diabetes?"
response = qa_chain.run(query)
# Output: "According to the clinical guidelines (source: diabetes-treatment.pdf),
# first-line therapy is metformin 500mg BID plus lifestyle modifications..."
```

**Comparison:**

| Metric | Fine-Tuning | RAG |
|--------|-------------|-----|
| Training time | 2 hours | 0 (instant) |
| Memory (inference) | 4 GB | 2 GB (cached) |
| Latency | 200ms | 600ms (retrieval + generation) |
| Accuracy | 87% | 92% |
| Hallucination rate | 8% | 3% |
| Update cost | High (retrain) | Low (update docs) |

**Conclusion**: RAG wins for fact-heavy tasks; fine-tuning better for style/reasoning.

---

### Example 4: Calculating PEFT Memory Savings

**Scenario**: Train Llama 2 7B on Google Colab (15GB T4 GPU)

**Full fine-tuning (impossible):**
```
Model weights (FP32):     28 GB
Gradients (FP32):         28 GB  
Optimizer states (Adam):  56 GB
Activations (batch=4):    8 GB
─────────────────────────────
Total:                   120 GB ❌ (exceeds 15GB limit)
```

**QLoRA (feasible):**
```
Model weights (4-bit):     3.5 GB ✅
LoRA adapters (FP32):      0.1 GB ✅
Gradients (LoRA only):     0.1 GB ✅
Optimizer states (LoRA):   0.2 GB ✅
Activations (batch=1):     2 GB ✅
─────────────────────────────
Total:                     5.9 GB ✅ (fits comfortably in 15GB)
```

**Code implementation:**
```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import get_peft_model, LoraConfig
import torch

# Load base model in 4-bit
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    quantization_config=bnb_config,
    device_map="auto"  # Auto-assign to GPU
)

# Add LoRA adapters
lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)

# Check memory usage
print(f"Total memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
# Output: Total memory: 5.87 GB ✅

# Verify trainable params
model.print_trainable_parameters()
# Output: trainable params: 4,194,304 || all params: 6,738,415,616 || trainable%: 0.062%
```

---

## Trade-offs & Pitfalls

### Decision Matrix 1: Quantization Level Selection

| **Precision** | **Memory** | **Accuracy** | **Use Case** | **Limitations** |
|---------------|------------|--------------|--------------|-----------------|
| **FP32** | 28 GB (7B) | 100% (baseline) | Research, high-end GPUs | Too large for most setups |
| **FP16** | 14 GB (7B) | 99.8% | Production inference | Still large for free GPUs |
| **8-bit** | 7 GB (7B) | 99.5% | Consumer GPUs (RTX 3090) | Requires `bitsandbytes` library |
| **4-bit (NF4)** | 3.5 GB (7B) | 97-99% | Free Colab, RTX 3060 | Requires QLoRA for training |

**Decision rule:**
- Use **FP32** if you have A100/V100 GPUs and need maximum accuracy
- Use **FP16** for standard cloud GPUs (T4, V100)
- Use **4-bit** for free Colab or consumer GPUs (RTX 3060/3070)

---

### Common Pitfall 1: Information Loss in Aggressive Quantization

**Problem**: 4-bit quantization loses precision, especially for outlier weights.

**Example:**
```python
import torch

# Original FP32 weights
weights_fp32 = torch.tensor([0.001, 0.5, 1.0, 100.0])  # Wide range

# Naive 4-bit quantization (16 levels)
w_min, w_max = weights_fp32.min(), weights_fp32.max()
quantized = torch.round((weights_fp32 - w_min) / (w_max - w_min) * 15)

print(f"Original: {weights_fp32}")
print(f"Quantized indices: {quantized}")
print(f"Reconstructed: {quantized / 15 * (w_max - w_min) + w_min}")

# Output:
# Original: tensor([  0.001,   0.500,   1.000, 100.000])
# Quantized indices: tensor([ 0.,  0.,  0., 15.])
# Reconstructed: tensor([  0.001,   0.001,   0.001, 100.000])
```

**Issue**: Small weights (0.5, 1.0) collapsed to zero!

**Solution**: Use NormalFloat4 (NF4) quantization:
- Assumes weights follow normal distribution
- Allocates more precision to common values
- Better preserves small weights

```python
# NF4 (used by bitsandbytes)
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",  # ✅ Use NF4 instead of uniform quantization
    bnb_4bit_compute_dtype=torch.float16
)
```

---

### Common Pitfall 2: LoRA Rank Too Low

**Problem**: Rank $r$ too low → insufficient capacity to learn task.

**Experiment:**
```python
# Fine-tune Llama 2 7B for code generation with different ranks

# Rank 1 (too low)
lora_config_r1 = LoraConfig(r=1, lora_alpha=2)
# Result: Validation loss stops improving after epoch 1
# Code quality: 45% pass rate

# Rank 4 (better)
lora_config_r4 = LoraConfig(r=4, lora_alpha=16)
# Result: Loss continues improving  
# Code quality: 68% pass rate

# Rank 16 (optimal)
lora_config_r16 = LoraConfig(r=16, lora_alpha=32)
# Result: Best performance
# Code quality: 82% pass rate

# Rank 64 (diminishing returns)
lora_config_r64 = LoraConfig(r=64, lora_alpha=128)
# Result: Marginal improvement over r=16
# Code quality: 84% pass rate
# Training time: 3× longer
```

**Guidelines:**
- **r=4**: Simple tasks (style transfer, simple Q&A)
- **r=8**: Standard tasks (instruction following, domain Q&A)
- **r=16**: Complex tasks (reasoning, code generation)
- **r=32+**: Research experiments (usually unnecessary)

**Trade-off:**
$$\text{Training time} \propto r^2 \quad \text{(quadratic scaling)}$$

---

### Common Pitfall 3: Wrong Modules Targeted

**Problem**: Applying LoRA to wrong layers wastes parameters.

**Transformer architecture refresher:**
```
Input → Embedding
  ↓
[ Self-Attention Block ]
  - q_proj (query)      ← LoRA here effective ✅
  - k_proj (key)        ← LoRA here effective ✅
  - v_proj (value)      ← LoRA here effective ✅
  - o_proj (output)     ← LoRA here effective ✅
[ MLP Block ]
  - gate_proj           ← LoRA here less effective ⚠️
  - up_proj             ← LoRA here less effective ⚠️
  - down_proj           ← LoRA here less effective ⚠️
  ↓
Output → Language Model Head
```

**Research finding** (Hu et al., 2021): Applying LoRA to attention layers (Q, K, V, O) captures 90%+ of full fine-tuning performance.

**Optimal configuration:**
```python
lora_config = LoraConfig(
    target_modules=[
        "q_proj",   # Query: Most important
        "k_proj",   # Key: Important for context
        "v_proj",   # Value: Critical for content
        "o_proj"    # Output: Important for aggregation
    ],
    # Don't target MLP unless you have extra compute
)
```

**Resource usage comparison:**

| Target Modules | Trainable Params | Training Time | Accuracy |
|----------------|------------------|---------------|----------|
| All layers | 12M | 100% | 87.5% |
| Q,K,V,O (attention) | 4M | 40% | 87.1% ✅ |
| Q,V only | 2M | 20% | 85.8% |

**Recommendation**: Start with Q,K,V,O; only add MLP if task requires it.

---

### Common Pitfall 4: Fine-Tuning When RAG Would Suffice

**Scenario**: Building a customer support chatbot for product documentation.

**Wrong approach (fine-tuning):**
```python
# Collect 10K Q&A pairs from documentation
# Fine-tune Llama 2 7B with QLoRA
# Cost: 2 hours training time
# Problem: Documentation updates require retraining!
```

**Right approach (RAG):**
```python
# Index documentation in vector database
# Deploy RAG system with GPT-3.5-Turbo
# Cost: $20/month (vector DB + API)
# Benefit: Real-time updates, no retraining
```

**Decision flowchart:**
```
Does task require learning new behavior/style?
├─ Yes → Consider fine-tuning
│   └─ Is data >1K examples?
│       ├─ Yes → Fine-tune with LoRA
│       └─ No → Try few-shot prompting first
└─ No → Use RAG
    └─ Is task fact-heavy?
        ├─ Yes → RAG is best choice ✅
        └─ No → Standard prompting may suffice
```

---

### Common Pitfall 5: Forgetting to Merge LoRA Adapters

**Problem**: Deploying model with separate adapters increases inference latency.

**During training** (adapters separate):
```python
base_model = load_quantized_model()  # 4-bit base
lora_adapters = LoraAdapters()       # FP32 adapters

# Forward pass requires two computations:
output = base_model(x) + lora_adapters(x)  # Slower!
```

**After training** (merge adapters):
```python
# Merge adapters into base model
merged_model = base_model.merge_and_unload()

# Save merged model
merged_model.save_pretrained("./llama2-medical-merged")

# Deploy merged model (faster inference)
output = merged_model(x)  # Single forward pass ✅
```

**Performance impact:**
- **Unmerged**: 250ms latency
- **Merged**: 180ms latency (28% faster)

---

## Mental Models

### Analogy 1: JPEG Compression for Neural Networks

**Concept**: Quantization is like JPEG compression for images.

**JPEG compression:**
- Original image: 24-bit RGB (16.7 million colors)
- Compressed: 8-bit palette (256 colors)
- File size: 10MB → 1MB (10× smaller)
- Quality: 95% visually identical

**Neural network quantization:**
- Original weights: FP32 (4.3 billion values)
- Quantized: 4-bit (16 discrete levels)
- Memory: 28GB → 3.5GB (8× smaller)
- Accuracy: 97% task performance

**Key insight**: Just as JPEGs sacrifice imperceptible details, quantization sacrifices negligible precision. Most applications can't tell the difference!

---

### Analogy 2: LoRA as Sticky Notes on a Textbook

**Concept**: LoRA adds small adapters to frozen base models.

**Traditional fine-tuning:**
- Buy a new textbook
- Rewrite every page with domain-specific content
- Expensive, time-consuming, wasteful

**LoRA approach:**
- Keep original textbook (frozen weights)
- Add sticky notes with corrections/additions (adapters)
- Fast, cheap, reversible

**Real-world parallel:**
- Base model = canonical textbook (e.g., medical school anatomy)
- LoRA adapters = sticky notes with hospital-specific protocols
- Multiple students (tasks) can use same textbook with different notes

**Extension**: Switching tasks means swapping sticky note sets (adapters), not buying new textbooks!

---

### Analogy 3: QLoRA as Zip Files + Highlighters

**Concept**: QLoRA combines compression (quantization) with targeted updates (LoRA).

**Setup:**
1. **Zip file** (quantization): Compress 100-page document to 12.5 pages (8× smaller)
2. **Highlighters** (LoRA): Highlight important sentences without editing full text

**Why it works:**
- Compressed file stays compressed (4-bit base model frozen)
- Highlights stored separately (LoRA adapters in FP32)
- Reading = decompress + apply highlights (forward pass dequantizes + adds LoRA)

**Memory breakdown:**
- Compressed document (base model): 3.5 GB
- Highlights file (LoRA): 100 MB
- Total: 3.6 GB (fits in backpack/GPU)

---

### Analogy 4: Fine-Tuning vs. RAG as Memorization vs. Reference

**Fine-tuning = Memorization:**
- Student memorizes textbook facts
- Fast recall during exam (low latency)
- Can't update knowledge without re-studying (retraining)
- May confuse similar facts (hallucination)

**RAG = Open-book exam:**
- Student references textbook during exam
- Slower (must search book first)
- Always has latest edition (real-time updates)
- Answers grounded in source material (low hallucination)

**Best student strategy**: Memorize reasoning patterns + reference specific facts (fine-tune + RAG)

---

### Analogy 5: Quantization Bit Precision as Ruler Measurements

**Concept**: Bit precision = measurement accuracy.

**32-bit (FP32)**: Micrometer (0.001mm precision)
- Use: Precision engineering, aerospace
- Overkill: Measuring table height

**16-bit (FP16)**: Digital caliper (0.01mm precision)
- Use: Most engineering, manufacturing
- Sweet spot: Balance of precision and cost

**8-bit**: Ruler (1mm precision)
- Use: Carpentry, construction
- Sufficient: For furniture, doors, walls

**4-bit**: Hand estimation (1cm precision)
- Use: Quick measurements, rough cuts
- Good enough: "About 2 meters tall"

**Key insight**: You don't need micrometer precision to build a bookshelf. Similarly, you don't need FP32 to run a chatbot!

---

### Analogy 6: LoRA Rank as Vocabulary Size

**Concept**: LoRA rank = expressive capacity.

**Rank 1** (r=1): Toddler vocabulary (50 words)
- Can express: Basic needs ("water," "hungry")
- Cannot express: Complex ideas

**Rank 4** (r=4): Elementary school vocabulary (5,000 words)
- Can express: Simple stories, basic concepts
- Cannot express: Technical discussions

**Rank 8** (r=8): High school vocabulary (15,000 words)
- Can express: Essays, arguments, nuance
- Sweet spot: Most tasks

**Rank 64** (r=64): PhD vocabulary (50,000+ words)
- Can express: Research papers, specialized jargon
- Overkill: Everyday conversation

**Guidelines**: Use smallest rank that captures task complexity (like choosing appropriate vocabulary level).

---

## Key Takeaways

### Quantization Fundamentals

1. **FP32 is overkill for inference**: Neural networks tolerate precision loss; 4-bit quantization preserves 97%+ accuracy.

2. **Memory scales linearly with precision**: FP32 (4 bytes) → FP16 (2 bytes) → 8-bit (1 byte) → 4-bit (0.5 bytes).

3. **NF4 outperforms uniform quantization**: NormalFloat4 allocates precision based on weight distributions, minimizing information loss.

4. **Quantization is inference-only by default**: Training requires FP16/FP32 gradients (QLoRA solves this).

5. **Dequantization happens on-the-fly**: 4-bit weights dequantized to FP16 during forward pass for computation.

### LoRA Architecture

6. **LoRA decomposes weight updates**: $\Delta W = BA$ where $B \in \mathbb{R}^{d \times r}, A \in \mathbb{R}^{r \times k}$ with $r \ll d, k$.

7. **Rank controls capacity**: Higher rank = more expressive, but diminishing returns beyond r=16 for most tasks.

8. **Target attention layers first**: Q, K, V, O projections capture 90% of full fine-tuning performance.

9. **Adapters merge after training**: Combine $W_{\text{base}} + BA$ for faster inference (no runtime penalty).

10. **Alpha scales LoRA contribution**: $\alpha / r$ ratio controls adapter influence; typical values: $\alpha = 2r$.

### QLoRA Efficiency

11. **QLoRA enables free GPU fine-tuning**: 7B models fit in 6GB VRAM (Google Colab T4 has 15GB).

12. **4-bit base + FP32 adapters**: Base model frozen in 4-bit, LoRA adapters trained in FP32 (best of both worlds).

13. **Double quantization saves 0.4GB**: Quantizing quantization constants reduces memory without accuracy loss.

14. **BitsAndBytes automates quantization**: `load_in_4bit=True` handles all complexity (NF4, double quant, compute dtype).

15. **Training time comparable to FP16**: QLoRA training speed ~90% of FP16 fine-tuning (slight dequantization overhead).

### PEFT Best Practices

16. **Start with rank 8**: Optimal balance for most tasks; adjust based on validation loss convergence.

17. **Dropout prevents overfitting**: Use `lora_dropout=0.05-0.1` for small datasets (<10K examples).

18. **Batch size = 1 for free Colab**: Larger batches exceed memory; use gradient accumulation instead.

19. **Monitor trainable parameter %**: Should be <1% of total parameters; if higher, reduce rank or target fewer modules.

20. **PEFT library supports all major models**: Llama, GPT, Mistral, Falcon, Gemma—same API across architectures.

### Fine-Tuning vs. RAG

21. **Fine-tuning learns behavior, RAG retrieves facts**: Use fine-tuning for style/reasoning, RAG for knowledge.

22. **RAG updates instantly, fine-tuning requires retraining**: Choose RAG for frequently changing data.

23. **Fine-tuning has lower latency**: Single forward pass (200ms) vs. RAG's retrieval + generation (600ms).

24. **RAG reduces hallucinations**: Responses grounded in retrieved documents; fine-tuned models still hallucinate.

25. **Combine both for best results**: Fine-tune for domain reasoning + RAG for specific facts (e.g., medical diagnosis logic + drug database).

### Resource Optimization

26. **Free Colab sufficient for 7B models**: T4 GPU (15GB) handles QLoRA fine-tuning with batch_size=1.

27. **Consumer GPUs (RTX 3060) can fine-tune**: 12GB VRAM + QLoRA = train 7B models at home.

28. **Cloud GPUs cost $0.50-5/hour**: A10 ($1.50/hr) or A100 ($4/hr) for faster training; avoid if budget-constrained.

29. **Training time scales with dataset size**: 1K examples = 30 min, 10K examples = 2-3 hours (rank 8, batch_size=4).

30. **Inference cost same as base model**: After merging adapters, fine-tuned model runs at original speed (no overhead).

---

**Next Steps**: In Chapter 22, we'll implement an end-to-end Llama 2 fine-tuning tutorial using QLoRA on Google Colab, covering dataset preparation, training, evaluation, and deployment to Hugging Face Hub.
