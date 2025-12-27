# Chapter 22: Llama 2 Fine-Tuning Tutorial - End-to-End Implementation

## Concept Overview

### From Theory to Practice: Fine-Tuning Llama 2 on Free Hardware

In Chapter 21, we explored the theoretical foundations of fine-tuning, quantization, and PEFT techniques. Now we'll apply this knowledge to fine-tune Meta's Llama 2 7B model on Google Colab's free T4 GPU (15GB VRAM) using QLoRA.

This chapter provides a **complete, reproducible tutorial** covering every step from environment setup to deploying your fine-tuned model to Hugging Face Hub. By the end, you'll have:

1. **Working knowledge** of the fine-tuning pipeline
2. **Trained model** on the Open Assistant Guanaco dataset
3. **Published model** on Hugging Face (shareable with community)
4. **Production-ready skills** for fine-tuning any LLM

### Why Llama 2?

**Meta's Llama 2** (released July 2023) is one of the most popular open-source LLMs:

- **Open license**: Free for commercial use (vs. LLaMA 1's research-only license)
- **Strong performance**: Competitive with GPT-3.5 on many benchmarks
- **Multiple sizes**: 7B, 13B, 70B parameters (we'll use 7B for free Colab)
- **Chat variant**: `Llama-2-7b-chat-hf` pre-tuned for conversations

**Model variants comparison:**

| Model | Parameters | VRAM (FP16) | VRAM (4-bit QLoRA) | Use Case |
|-------|------------|-------------|---------------------|----------|
| Llama 2 7B | 7 billion | 14 GB | 4 GB | Free Colab, RTX 3060 |
| Llama 2 13B | 13 billion | 26 GB | 7 GB | RTX 3090, A10 |
| Llama 2 70B | 70 billion | 140 GB | 35 GB | A100 (multiple GPUs) |

We'll use **7B** as it fits comfortably in Colab's 15GB limit.

### Dataset: Open Assistant Guanaco

**Open Assistant** is a community-driven project to create high-quality instruction datasets. The **Guanaco** subset contains:

- **9,846 conversation pairs** (human instruction → assistant response)
- **Multilingual**: English, Spanish, German, Chinese, and more
- **Diverse topics**: Coding, math, creative writing, Q&A
- **Format**: JSON with `human` and `assistant` keys

**Example conversation:**
```json
{
  "conversations": [
    {"from": "human", "value": "Explain quantum entanglement"},
    {"from": "assistant", "value": "Quantum entanglement is a phenomenon where..."}
  ]
}
```

We'll convert this to Llama 2's prompt format and fine-tune on 1,000 examples (reduced from 10K for free Colab time constraints).

---

## Core Theory

### Llama 2 Prompt Template

Unlike GPT models with simple user/assistant formatting, Llama 2 requires a **specific prompt structure** for optimal performance:

**Official Llama 2 chat template:**
```
<s>[INST] <<SYS>>
{system_prompt}
<</SYS>>

{user_message} [/INST] {assistant_response} </s>
```

**Components:**
- `<s>`: Beginning of sequence token
- `[INST]`: Instruction delimiter (marks user input)
- `<<SYS>>...<</ SYS>>`: Optional system prompt
- `[/INST]`: End of instruction (marks start of assistant response)
- `</s>`: End of sequence token

**Single-turn example (no system prompt):**
```
<s>[INST] What is the capital of France? [/INST] The capital of France is Paris. </s>
```

**Multi-turn conversation:**
```
<s>[INST] What is the capital of France? [/INST] The capital of France is Paris. </s>
<s>[INST] What is its population? [/INST] Paris has approximately 2.2 million residents. </s>
```

**Why this format matters:**
- Llama 2 **trained** with these special tokens during instruction fine-tuning
- Using different formats degrades performance by ~10-15%
- Tokenizer recognizes these patterns for optimal attention

---

### QLoRA Configuration for Llama 2

#### BitsAndBytes Configuration

**Goal**: Load 7B model in 4-bit precision (3.5GB instead of 28GB).

```python
from transformers import BitsAndBytesConfig
import torch

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,                     # Enable 4-bit quantization
    bnb_4bit_quant_type="nf4",             # NormalFloat4 (optimal for neural nets)
    bnb_4bit_use_double_quant=True,        # Quantize quantization constants (saves 0.4GB)
    bnb_4bit_compute_dtype=torch.float16   # Compute in FP16 (faster than FP32)
)
```

**Parameter explanation:**

1. **`load_in_4bit=True`**: Activates 4-bit quantization
   - Weights stored as 4-bit integers
   - Reduces memory by 8× (32-bit → 4-bit)

2. **`bnb_4bit_quant_type="nf4"`**: Uses NormalFloat4 format
   - Assumes weights follow normal distribution (they do!)
   - Better precision allocation than uniform quantization
   - Preserves accuracy: 97-99% of FP32 performance

3. **`bnb_4bit_use_double_quant=True`**: Quantizes scaling factors
   - Quantization requires storing min/max values per block
   - Double quantization compresses these too
   - Saves ~400MB for 7B models

4. **`bnb_4bit_compute_dtype=torch.float16`**: Computation precision
   - Dequantizes 4-bit → FP16 during forward/backward pass
   - FP16 is 2× faster than FP32 on modern GPUs
   - Still maintains accuracy for training

**Memory breakdown (Llama 2 7B):**
```
Without quantization (FP32):     28.0 GB
With FP16:                       14.0 GB
With 8-bit quantization:          7.0 GB
With 4-bit NF4 + double quant:    3.5 GB ✅ (fits in Colab!)
```

#### LoRA Configuration

**Goal**: Train only 0.06% of parameters while maintaining 90%+ performance.

```python
from peft import LoraConfig

lora_config = LoraConfig(
    r=8,                                # Rank: controls adapter capacity
    lora_alpha=32,                      # Scaling factor: α/r = 32/8 = 4
    target_modules=[                    # Which layers to apply LoRA
        "q_proj",                       # Query projection (attention)
        "k_proj",                       # Key projection
        "v_proj",                       # Value projection
        "o_proj"                        # Output projection
    ],
    lora_dropout=0.05,                  # Dropout for regularization
    bias="none",                        # Don't train bias terms
    task_type="CAUSAL_LM"               # Causal language modeling
)
```

**Parameter selection reasoning:**

1. **`r=8`**: Optimal rank for instruction fine-tuning
   - Too low (r=4): May underfit complex tasks
   - Too high (r=32): Diminishing returns, slower training
   - Sweet spot: r=8-16 for most tasks

2. **`lora_alpha=32`**: Controls LoRA influence
   - Effective scaling: α/r = 32/8 = 4
   - Higher α → stronger adapter influence
   - Typical range: 2r to 4r

3. **`target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]`**:
   - Targets **attention layers only** (not MLP)
   - Research shows attention layers capture 90% of fine-tuning gains
   - Reduces trainable params: 12M → 4M (3× faster training)

4. **`lora_dropout=0.05`**: Prevents overfitting
   - Randomly drops LoRA outputs during training
   - Essential for small datasets (<10K examples)
   - Typical range: 0.05-0.1

**Trainable parameters calculation:**
```python
# Llama 2 7B attention dimensions
d_model = 4096          # Hidden dimension
d_k = d_model           # Key/query dimension
d_v = d_model           # Value dimension

# LoRA params per layer (rank=8)
q_proj_lora = d_model * 8 + 8 * d_model = 65,536
k_proj_lora = d_model * 8 + 8 * d_model = 65,536
v_proj_lora = d_model * 8 + 8 * d_model = 65,536
o_proj_lora = d_model * 8 + 8 * d_model = 65,536

# Total per layer = 262,144 params
# Llama 2 7B has 32 layers
# Total LoRA params = 32 × 262,144 = 8,388,608 (~8M params)

# Percentage of base model
8M / 7,000M = 0.11% trainable ✅
```

---

### Training Arguments

**Goal**: Configure training hyperparameters for optimal convergence on free Colab.

```python
from transformers import TrainingArguments

training_args = TrainingArguments(
    output_dir="./llama2-guanaco",           # Save directory
    num_train_epochs=1,                      # Training epochs
    per_device_train_batch_size=1,           # Batch size (limited by VRAM)
    gradient_accumulation_steps=4,           # Simulate batch_size=4
    learning_rate=2e-4,                      # Learning rate
    fp16=True,                               # Mixed precision training
    logging_steps=10,                        # Log every 10 steps
    save_strategy="epoch",                   # Save after each epoch
    optim="paged_adamw_8bit",                # 8-bit Adam optimizer
    warmup_steps=50,                         # Learning rate warmup
    max_grad_norm=1.0,                       # Gradient clipping
)
```

**Parameter justification:**

1. **`num_train_epochs=1`**: Limited by Colab time
   - Free Colab disconnects after ~12 hours
   - 1 epoch on 1K examples ≈ 30-45 minutes
   - Production: Use 3-5 epochs for better convergence

2. **`per_device_train_batch_size=1`**: Memory constraint
   - Batch size 2+ exceeds 15GB VRAM
   - Gradient accumulation simulates larger batches

3. **`gradient_accumulation_steps=4`**: Effective batch size
   - Accumulates gradients over 4 forward passes
   - Updates weights every 4 steps
   - Effective batch size = 1 × 4 = 4

4. **`learning_rate=2e-4`**: Standard for LoRA fine-tuning
   - Higher than full fine-tuning (2e-5)
   - LoRA adapters need stronger updates
   - Typical range: 1e-4 to 3e-4

5. **`fp16=True`**: Mixed precision training
   - Uses FP16 for forward/backward pass
   - FP32 for optimizer updates (stability)
   - 2× faster training, no accuracy loss

6. **`optim="paged_adamw_8bit"`**: Memory-efficient optimizer
   - Standard Adam requires 2× model params for momentum/variance
   - 8-bit Adam reduces optimizer memory by 8×
   - Essential for fitting in 15GB VRAM

7. **`warmup_steps=50`**: Gradual learning rate increase
   - Prevents large weight updates early in training
   - Stabilizes training (especially with large LR)

**Training time estimate:**
```
Dataset: 1,000 examples
Batch size (effective): 4
Steps per epoch: 1000 / 4 = 250 steps
Time per step: ~7 seconds (T4 GPU)
Total time: 250 × 7 = 1,750 seconds ≈ 30 minutes ✅
```

---

## Practical Examples

### Example 1: Complete Google Colab Setup

**Step 1: Install required packages**

```python
# Install libraries (run in Colab cell)
!pip install -q accelerate==0.21.0
!pip install -q peft==0.4.0
!pip install -q bitsandbytes==0.40.2
!pip install -q transformers==4.31.0
!pip install -q trl==0.4.7
!pip install -q datasets==2.14.0
```

**Library purposes:**
- `accelerate`: Distributed training, device management
- `peft`: LoRA implementation
- `bitsandbytes`: 4-bit/8-bit quantization
- `transformers`: Hugging Face model library
- `trl`: Supervised fine-tuning trainer (SFT)
- `datasets`: Dataset loading and processing

**Step 2: Check GPU availability**

```python
import torch

# Verify CUDA (GPU) is available
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# Expected output on free Colab:
# CUDA available: True
# GPU: Tesla T4
# VRAM: 15.11 GB
```

**If GPU not available:**
1. Go to Runtime → Change runtime type
2. Select **GPU** (not CPU or TPU)
3. Restart runtime

**Step 3: Hugging Face authentication**

```python
from huggingface_hub import login

# Enter your Hugging Face token (get from: https://huggingface.co/settings/tokens)
login(token="hf_YOUR_TOKEN_HERE")

# Why needed:
# 1. Access Llama 2 (requires acceptance of Meta's license)
# 2. Push fine-tuned model to your Hugging Face profile
```

**Get token:**
1. Go to https://huggingface.co/settings/tokens
2. Click "New token"
3. Select "Write" access
4. Copy token

**Accept Llama 2 license:**
1. Visit https://huggingface.co/meta-llama/Llama-2-7b-chat-hf
2. Click "Access repository"
3. Accept Meta's license agreement
4. Wait ~5 minutes for approval (automatic)

---

### Example 2: Loading and Configuring Llama 2

**Step 1: Load base model in 4-bit**

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

# Model ID (two options)
model_id = "meta-llama/Llama-2-7b-chat-hf"  # Official (requires license)
# OR
model_id = "NousResearch/Llama-2-7b-chat-hf"  # Mirror (no license needed)

# Configure 4-bit quantization
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16
)

# Load model
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",              # Automatically assign to GPU
    trust_remote_code=True          # Trust model code
)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    model_id,
    trust_remote_code=True
)
tokenizer.pad_token = tokenizer.eos_token  # Set padding token
tokenizer.padding_side = "right"           # Pad on right for causal LM

print(f"✅ Model loaded: {model.get_memory_footprint() / 1e9:.2f} GB")
# Expected: ✅ Model loaded: 3.89 GB
```

**Memory usage breakdown:**
```python
import torch

print("\n📊 Memory Usage:")
print(f"Allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
print(f"Reserved: {torch.cuda.memory_reserved() / 1e9:.2f} GB")

# Output:
# 📊 Memory Usage:
# Allocated: 3.89 GB (4-bit model)
# Reserved: 4.12 GB (includes buffers)
```

**Step 2: Apply LoRA configuration**

```python
from peft import LoraConfig, get_peft_model

# Configure LoRA
lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# Apply LoRA to model
model = get_peft_model(model, lora_config)

# Print trainable parameters
model.print_trainable_parameters()

# Output:
# trainable params: 4,194,304 || all params: 6,742,609,920 || trainable%: 0.062%
```

**Verification:**
```python
# Check which parameters are trainable
for name, param in model.named_parameters():
    if param.requires_grad:
        print(f"✅ {name}: {param.shape}")

# Output (sample):
# ✅ base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight: torch.Size([8, 4096])
# ✅ base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight: torch.Size([4096, 8])
# ... (only LoRA adapters trainable)
```

---

### Example 3: Dataset Preparation

**Step 1: Load Open Assistant Guanaco dataset**

```python
from datasets import load_dataset

# Load dataset from Hugging Face
dataset = load_dataset(
    "timdettmers/openassistant-guanaco",
    split="train"
)

print(f"📦 Dataset size: {len(dataset)} examples")
# Output: 📦 Dataset size: 9,846 examples

# Inspect first example
print("\n🔍 Sample conversation:")
print(dataset[0])

# Output:
# {
#   'text': '### Human: Explain quantum entanglement\n### Assistant: Quantum entanglement is...'
# }
```

**Dataset structure:**
- Each example has a `text` field with pre-formatted conversation
- Format: `### Human: {question}\n### Assistant: {answer}`
- We need to convert to Llama 2's format: `<s>[INST] {question} [/INST] {answer} </s>`

**Step 2: Convert to Llama 2 format**

```python
def format_to_llama2(example):
    """Convert Guanaco format to Llama 2 chat format"""
    text = example["text"]
    
    # Replace Guanaco markers with Llama 2 markers
    text = text.replace("### Human:", "<s>[INST]")
    text = text.replace("### Assistant:", "[/INST]")
    text = text + " </s>"
    
    return {"text": text}

# Apply formatting
dataset = dataset.map(format_to_llama2)

print("✅ Formatted example:")
print(dataset[0]["text"][:200])

# Output:
# <s>[INST] Explain quantum entanglement [/INST] Quantum entanglement is a 
# phenomenon where two particles become connected... </s>
```

**Step 3: Create training subset (for free Colab)**

```python
# Use only 1,000 examples (faster training)
train_dataset = dataset.shuffle(seed=42).select(range(1000))

print(f"🎯 Training on {len(train_dataset)} examples")
# Output: 🎯 Training on 1,000 examples

# Why limit to 1K?
# - Free Colab has time limits (~30 min training)
# - Full 10K dataset takes 3-4 hours
# - 1K examples sufficient for demonstration

# For production: Use full dataset + more epochs
# train_dataset = dataset  # All 9,846 examples
# num_train_epochs = 3     # Better convergence
```

**Step 4: Verify tokenization**

```python
# Test tokenization on first example
sample = train_dataset[0]["text"]
tokens = tokenizer(sample, return_tensors="pt")

print(f"📝 Input text length: {len(sample)} chars")
print(f"🔢 Token count: {tokens['input_ids'].shape[1]} tokens")
print(f"✅ Max model context: 4096 tokens")

# Output:
# 📝 Input text length: 324 chars
# 🔢 Token count: 87 tokens
# ✅ Max model context: 4096 tokens (fits!)
```

---

### Example 4: Training the Model

**Step 1: Configure training arguments**

```python
from transformers import TrainingArguments

training_args = TrainingArguments(
    output_dir="./llama2-guanaco-finetuned",
    num_train_epochs=1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    fp16=True,
    logging_steps=10,
    save_strategy="epoch",
    optim="paged_adamw_8bit",
    warmup_steps=50,
    max_grad_norm=1.0,
    report_to="none"  # Disable wandb/tensorboard (optional)
)
```

**Step 2: Create SFT Trainer**

```python
from trl import SFTTrainer

trainer = SFTTrainer(
    model=model,
    train_dataset=train_dataset,
    args=training_args,
    tokenizer=tokenizer,
    dataset_text_field="text",     # Which field contains text
    max_seq_length=512,            # Max sequence length
    packing=False                  # Don't pack multiple examples
)

print("✅ Trainer initialized")
```

**Why SFTTrainer (not standard Trainer)?**
- **SFTTrainer** (Supervised Fine-Tuning Trainer) designed for instruction tuning
- Handles text-only datasets automatically
- Optimized for causal language models
- Includes best practices (gradient checkpointing, etc.)

**Step 3: Start training**

```python
# Train the model
print("🚀 Starting training...")
trainer.train()

# Output (sample logs):
# Step 10/250 | Loss: 2.456 | LR: 4.0e-5
# Step 20/250 | Loss: 2.123 | LR: 8.0e-5
# Step 30/250 | Loss: 1.897 | LR: 1.2e-4
# ...
# Step 250/250 | Loss: 0.782 | LR: 2.0e-4
# ✅ Training complete! Time: 28m 34s
```

**Training metrics explanation:**
- **Loss**: How well model predicts next token (lower = better)
- **LR**: Current learning rate (increases during warmup)
- **Time**: ~7 seconds per step on T4 GPU

**Loss trajectory (expected):**
```
Initial loss: ~2.5 (untrained adapters)
After 50 steps: ~1.8
After 100 steps: ~1.2
After 250 steps: ~0.8 (good convergence)
```

**Step 4: Save fine-tuned model**

```python
# Save LoRA adapters
trainer.model.save_pretrained("./llama2-guanaco-finetuned")
tokenizer.save_pretrained("./llama2-guanaco-finetuned")

print("💾 Model saved locally")

# File structure:
# llama2-guanaco-finetuned/
# ├── adapter_config.json      # LoRA configuration
# ├── adapter_model.bin         # LoRA weights (~16MB)
# └── tokenizer files
```

**Why so small?**
- Only LoRA adapters saved (~4M params × 4 bytes = 16MB)
- Base model not saved (use original Llama 2)
- Total download for users: 16MB (not 14GB!)

---

### Example 5: Testing the Fine-Tuned Model

**Step 1: Load fine-tuned model**

```python
from peft import PeftModel

# Load base model (4-bit)
base_model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto"
)

# Load LoRA adapters
model = PeftModel.from_pretrained(
    base_model,
    "./llama2-guanaco-finetuned"
)

print("✅ Fine-tuned model loaded")
```

**Step 2: Compare base vs. fine-tuned**

```python
# Test prompt
prompt = "<s>[INST] Explain what is a large language model [/INST]"

# Tokenize
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

# Generate with BASE model (without LoRA)
base_model.eval()
with torch.no_grad():
    outputs_base = base_model.generate(
        **inputs,
        max_new_tokens=100,
        do_sample=True,
        temperature=0.7,
        top_p=0.9
    )
    
response_base = tokenizer.decode(outputs_base[0], skip_special_tokens=True)
print("🔵 Base model response:")
print(response_base)
print()

# Generate with FINE-TUNED model (with LoRA)
model.eval()
with torch.no_grad():
    outputs_finetuned = model.generate(
        **inputs,
        max_new_tokens=100,
        do_sample=True,
        temperature=0.7,
        top_p=0.9
    )
    
response_finetuned = tokenizer.decode(outputs_finetuned[0], skip_special_tokens=True)
print("🟢 Fine-tuned model response:")
print(response_finetuned)
```

**Expected output:**

**🔵 Base model (no fine-tuning):**
```
A large language model is a type of artificial intelligence model that is trained
on large amounts of text data. It can generate text, answer questions, and more.
Some examples include GPT-3 and BERT.
```

**🟢 Fine-tuned model (with LoRA):**
```
A large language model (LLM) is a type of artificial intelligence trained on vast 
amounts of text data to understand and generate human-like text. LLMs use deep 
learning architectures, specifically transformers, which employ self-attention 
mechanisms to process sequential data efficiently.

Key characteristics of LLMs include:
1. Scale: Billions of parameters (e.g., GPT-3 has 175B parameters)
2. Pre-training: Trained on diverse internet text
3. Few-shot learning: Can adapt to new tasks with minimal examples
...
```

**Improvements observed:**
- ✅ More detailed explanations
- ✅ Better structure (numbered lists)
- ✅ Technical accuracy
- ✅ Conversational tone (from Guanaco dataset style)

**Step 3: Interactive testing**

```python
def chat(message):
    """Interactive chat function"""
    prompt = f"<s>[INST] {message} [/INST]"
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    
    outputs = model.generate(
        **inputs,
        max_new_tokens=200,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.1
    )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Extract only assistant response
    response = response.split("[/INST]")[-1].strip()
    return response

# Test various queries
queries = [
    "What is quantum entanglement?",
    "Write a Python function to calculate Fibonacci numbers",
    "Explain the transformer architecture"
]

for query in queries:
    print(f"\n❓ {query}")
    print(f"💬 {chat(query)}")
```

---

### Example 6: Deploying to Hugging Face Hub

**Step 1: Push model to Hub**

```python
from huggingface_hub import login

# Login (if not already)
login(token="hf_YOUR_TOKEN_HERE")

# Push LoRA adapters to Hugging Face
model.push_to_hub(
    "YOUR_USERNAME/llama2-7b-guanaco-finetuned",  # Repository name
    use_auth_token=True,
    commit_message="Fine-tuned Llama 2 7B on Open Assistant Guanaco (1K examples)"
)

tokenizer.push_to_hub(
    "YOUR_USERNAME/llama2-7b-guanaco-finetuned",
    use_auth_token=True
)

print("✅ Model published to Hugging Face!")
print("🔗 View at: https://huggingface.co/YOUR_USERNAME/llama2-7b-guanaco-finetuned")
```

**Repository structure on Hugging Face:**
```
YOUR_USERNAME/llama2-7b-guanaco-finetuned/
├── adapter_config.json       # LoRA config
├── adapter_model.bin         # LoRA weights (16MB)
├── tokenizer_config.json
├── tokenizer.model
└── README.md                 # Auto-generated model card
```

**Step 2: Load from Hub (anywhere)**

```python
# Anyone can now load your model!
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load base model
base_model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-chat-hf",
    load_in_4bit=True,
    device_map="auto"
)

# Load YOUR fine-tuned adapters
model = PeftModel.from_pretrained(
    base_model,
    "YOUR_USERNAME/llama2-7b-guanaco-finetuned"
)

tokenizer = AutoTokenizer.from_pretrained(
    "YOUR_USERNAME/llama2-7b-guanaco-finetuned"
)

# Use model
prompt = "<s>[INST] Explain neural networks [/INST]"
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_new_tokens=100)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

**Community impact:**
- ✅ Model discoverable via search
- ✅ Download metrics tracked
- ✅ Users can provide feedback
- ✅ Builds your ML portfolio

**Example**: The tutorial author's model ([entbappy/llama-2-7b-chat-finetune](https://huggingface.co/entbappy/llama-2-7b-chat-finetune)) has been downloaded 65+ times!

---

### Example 7: Merging Adapters for Production

**Why merge?**
- LoRA adapters add latency (two forward passes: base + adapter)
- Merging combines weights: $W_{\text{final}} = W_{\text{base}} + BA$
- Result: Single model, same speed as base model

**Step 1: Merge LoRA into base model**

```python
from peft import PeftModel
import torch

# Load base model (FP16, not 4-bit for merging)
base_model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-chat-hf",
    torch_dtype=torch.float16,
    device_map="auto"
)

# Load LoRA adapters
model = PeftModel.from_pretrained(
    base_model,
    "./llama2-guanaco-finetuned"
)

# Merge adapters into base model
merged_model = model.merge_and_unload()

print("✅ Adapters merged into base model")
```

**Step 2: Save merged model**

```python
# Save full model (FP16)
merged_model.save_pretrained(
    "./llama2-guanaco-merged",
    safe_serialization=True  # Use safetensors format
)

tokenizer.save_pretrained("./llama2-guanaco-merged")

print(f"💾 Merged model size: {os.path.getsize('./llama2-guanaco-merged/model.safetensors') / 1e9:.2f} GB")
# Output: 💾 Merged model size: 13.48 GB (FP16)
```

**Step 3: Quantize merged model (optional)**

```python
# Convert merged FP16 model to 4-bit for deployment
merged_model_4bit = AutoModelForCausalLM.from_pretrained(
    "./llama2-guanaco-merged",
    quantization_config=bnb_config,
    device_map="auto"
)

# Now you have a single 4-bit model (3.5GB) with fine-tuning baked in!
```

**Latency comparison:**

| Setup | Forward Pass | Latency |
|-------|--------------|---------|
| Base model (4-bit) | 1 pass | 180 ms |
| Base + LoRA (separate) | 2 passes | 250 ms ❌ |
| Merged model (4-bit) | 1 pass | 180 ms ✅ |

**Best practice**: Merge before production deployment!

---

## Trade-offs & Pitfalls

### Decision Matrix 1: Training Duration vs. Dataset Size

| Dataset Size | Epochs | Training Time (T4) | Quality | Use Case |
|--------------|--------|--------------------|---------|-----------| 
| 100 examples | 5 | 5 min | Poor | Proof of concept only |
| 1K examples | 1 | 30 min | Good | Free Colab demo ✅ |
| 1K examples | 3 | 90 min | Better | Improved quality |
| 10K examples | 1 | 4 hours | Good | Production (cloud GPU) |
| 10K examples | 3 | 12 hours | Best | Production (paid Colab/A10) |

**Guidelines:**
- **<100 examples**: Too small, will overfit
- **100-1K**: Minimum viable dataset
- **1K-10K**: Sweet spot for most tasks
- **>10K**: Diminishing returns unless very complex task

---

### Common Pitfall 1: Forgetting to Accept Llama 2 License

**Error message:**
```
HTTPError: 401 Client Error: Repository Not Found
```

**Cause**: Haven't accepted Meta's license agreement

**Solution:**
1. Visit https://huggingface.co/meta-llama/Llama-2-7b-chat-hf
2. Click "Access repository"
3. Accept license
4. Wait 5 minutes for approval
5. Retry loading model

**Alternative**: Use `NousResearch/Llama-2-7b-chat-hf` (no license required)

---

### Common Pitfall 2: Colab Runtime Crashes (Out of Memory)

**Symptoms:**
- "CUDA out of memory" error
- Kernel crashes during training
- Runtime disconnects

**Causes & Solutions:**

**Cause 1: Batch size too large**
```python
# ❌ This crashes
per_device_train_batch_size=4  # 4× memory usage

# ✅ Use gradient accumulation instead
per_device_train_batch_size=1
gradient_accumulation_steps=4  # Same effective batch size
```

**Cause 2: Sequence length too long**
```python
# ❌ Long sequences = more activations
max_seq_length=2048  # 2048 tokens

# ✅ Reduce if hitting OOM
max_seq_length=512   # 4× less memory
```

**Cause 3: Not using 8-bit optimizer**
```python
# ❌ Standard Adam uses 2× memory
optim="adamw_torch"

# ✅ 8-bit Adam saves ~4GB
optim="paged_adamw_8bit"
```

**Emergency fix: Restart runtime**
```python
# Clear CUDA cache
import torch
torch.cuda.empty_cache()

# Or restart runtime: Runtime → Restart runtime
```

---

### Common Pitfall 3: Model Not Learning (Loss Not Decreasing)

**Symptom**: Loss stays constant or increases

**Diagnostic checklist:**

**1. Learning rate too low**
```python
# ❌ Too conservative
learning_rate=2e-5  # Fine for full fine-tuning, too low for LoRA

# ✅ LoRA needs higher LR
learning_rate=2e-4  # 10× higher
```

**2. LoRA rank too low**
```python
# ❌ Insufficient capacity
r=1  # Can't learn complex patterns

# ✅ Increase rank
r=8  # Balanced capacity
```

**3. Wrong target modules**
```python
# ❌ Only targeting one layer
target_modules=["q_proj"]  # Too restrictive

# ✅ Target all attention projections
target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
```

**4. Dataset issues**
```python
# Check dataset formatting
print(train_dataset[0])

# Should contain Llama 2 format:
# <s>[INST] {prompt} [/INST] {response} </s>

# If not, apply formatting function
```

---

### Common Pitfall 4: Slow Training Speed

**Benchmark**: Should see ~7 seconds/step on T4 GPU

**If slower (>15 seconds/step):**

**Cause 1: FP16 not enabled**
```python
# ❌ Using FP32 (2× slower)
fp16=False

# ✅ Enable mixed precision
fp16=True
```

**Cause 2: Logging too frequently**
```python
# ❌ Logs every step (I/O overhead)
logging_steps=1

# ✅ Log every 10-50 steps
logging_steps=10
```

**Cause 3: Not using GPU**
```python
# Check device
print(f"Model device: {model.device}")

# Should be: cuda:0
# If cpu, check runtime type (must be GPU)
```

**Cause 4: Saving too often**
```python
# ❌ Saves every 10 steps (slow)
save_strategy="steps"
save_steps=10

# ✅ Save only at epoch end
save_strategy="epoch"
```

---

### Common Pitfall 5: Overfitting on Small Datasets

**Symptoms:**
- Training loss very low (<0.1)
- Validation loss increasing
- Model repeats training examples verbatim

**Solutions:**

**1. Increase dropout**
```python
# ❌ No regularization
lora_dropout=0.0

# ✅ Add dropout
lora_dropout=0.1  # Or 0.15 for very small datasets
```

**2. Early stopping**
```python
from transformers import EarlyStoppingCallback

# Stop if validation loss doesn't improve
trainer = SFTTrainer(
    model=model,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,  # Add validation set
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
)
```

**3. Reduce epochs**
```python
# ❌ Too many epochs on small data
num_train_epochs=10  # Overfits

# ✅ Fewer epochs
num_train_epochs=1  # Or 2-3 max
```

**4. Data augmentation**
```python
# Paraphrase training examples
def augment_data(example):
    # Use GPT-4 to rephrase questions
    # Or manually create variations
    pass
```

---

### Common Pitfall 6: Poor Generation Quality

**Symptoms:**
- Repetitive text
- Incoherent responses
- Ignoring prompt

**Cause 1: Bad generation parameters**
```python
# ❌ Deterministic (always same output)
do_sample=False

# ✅ Enable sampling
do_sample=True
temperature=0.7  # Controls randomness (0.5-1.0)
top_p=0.9        # Nucleus sampling
repetition_penalty=1.1  # Prevents loops
```

**Cause 2: Prompt formatting wrong**
```python
# ❌ Missing special tokens
prompt = "What is AI?"

# ✅ Use Llama 2 format
prompt = "<s>[INST] What is AI? [/INST]"
```

**Cause 3: Not enough training**
```python
# ❌ Only 50 steps
num_train_epochs=1
len(train_dataset)=50

# ✅ Train longer or get more data
num_train_epochs=3
len(train_dataset)=1000
```

**Cause 4: Wrong base model**
```python
# ❌ Using base model (not chat-tuned)
model_id = "meta-llama/Llama-2-7b-hf"

# ✅ Use chat variant
model_id = "meta-llama/Llama-2-7b-chat-hf"  # Better for conversations
```

---

## Mental Models

### Analogy 1: Fine-Tuning as Teaching a Specialist

**Concept**: Llama 2 is a generalist; fine-tuning creates a specialist.

**Base Llama 2 = General practitioner doctor:**
- Knows broad medical knowledge
- Can diagnose common conditions
- Gives generic advice

**Fine-tuned Llama 2 = Cardiologist:**
- Specialized in heart conditions
- Uses domain-specific terminology
- Provides detailed protocols

**Training process = Residency program:**
- Residency = fine-tuning dataset
- Case studies = training examples
- Supervising doctor = loss function

**After fine-tuning:**
- Retains general knowledge (doesn't forget basic medicine)
- Adds specialized skills (heart disease expert)
- Responds in specialized style (medical protocols)

---

### Analogy 2: LoRA Adapters as Skill Modules

**Concept**: LoRA adapters are swappable skill modules.

**Base model = Swiss Army knife:**
- Has basic tools (knife, screwdriver)
- Works for general tasks

**LoRA adapters = Specialized attachments:**
- Medical LoRA = Surgical tools attachment
- Code LoRA = Circuit board tools attachment
- Legal LoRA = Document processing attachment

**Swapping adapters = Changing attachments:**
```python
# Use medical adapter
model = PeftModel.from_pretrained(base, "medical-lora")
response = model.generate("Diagnose symptoms...")

# Swap to code adapter
model = PeftModel.from_pretrained(base, "code-lora")
response = model.generate("Write a sorting algorithm...")
```

**Key insight**: One base model + multiple adapters = Multi-skilled assistant!

---

### Analogy 3: Gradient Accumulation as Piggy Bank Savings

**Concept**: Gradient accumulation simulates large batches on small GPUs.

**Standard training (batch_size=4):**
- Process 4 examples → Calculate gradient → Update weights → Repeat
- Like buying $100 item: Need $100 in wallet immediately

**Gradient accumulation (batch_size=1, grad_accum=4):**
- Process 1 example → Save gradient (don't update)
- Process 2nd example → Add to saved gradient
- Process 3rd example → Add to saved gradient
- Process 4th example → Add to saved gradient
- Now update weights with accumulated gradient

**Piggy bank analogy:**
- Can't afford $100 item today
- Save $25/week for 4 weeks
- Buy item after accumulating $100

**Why it works:**
- Same mathematical result as batch_size=4
- Uses 4× less memory (processes 1 at a time)
- Only downside: 4× slower (but better than OOM!)

---

### Analogy 4: Quantization as Movie Compression

**Concept**: Quantization reduces model precision like video compression.

**Original movie (FP32):**
- 4K resolution, 60 FPS, lossless audio
- File size: 50 GB
- Quality: Perfect

**Compressed movie (4-bit):**
- 1080p resolution, 30 FPS, compressed audio
- File size: 6 GB (8× smaller)
- Quality: 95% as good (most people can't tell)

**Neural network parallel:**
- FP32 model: 28 GB, 100% accuracy
- 4-bit model: 3.5 GB, 97-99% accuracy
- Trade-off: Worth it!

**Key insight**: Just as Netflix doesn't stream 4K to everyone (bandwidth), we don't need FP32 for chatbots (overkill).

---

### Analogy 5: Hugging Face Hub as GitHub for Models

**Concept**: Hugging Face Hub is version control + sharing for ML models.

**GitHub (for code):**
- Push code: `git push origin main`
- Clone code: `git clone https://github.com/user/repo`
- Track versions: Commits, branches

**Hugging Face Hub (for models):**
- Push model: `model.push_to_hub("user/model")`
- Load model: `AutoModel.from_pretrained("user/model")`
- Track versions: Model cards, commits

**Community benefits:**
- ✅ Discover models via search
- ✅ Download pre-trained models
- ✅ Build on others' work
- ✅ Share your contributions

**Your portfolio:**
- Published models = GitHub repositories
- Download count = Stars/forks
- Shows expertise to employers!

---

### Analogy 6: Free Colab as Public Library Computer

**Concept**: Free Colab has limitations; plan accordingly.

**Public library computer:**
- ✅ Free access to powerful computer
- ⚠️ Time limit: 2 hours per session
- ⚠️ Can't install permanent software
- ⚠️ Session ends if idle

**Free Colab:**
- ✅ Free T4 GPU (15GB VRAM)
- ⚠️ Time limit: ~12 hours, disconnects after 90 min idle
- ⚠️ Can't save files permanently (mount Google Drive)
- ⚠️ Session resets daily

**Best practices:**
1. **Save frequently**: Push to Hugging Face Hub
2. **Use checkpoints**: Save after each epoch
3. **Keep active**: Run print statement every hour
4. **Backup work**: Mount Google Drive

**When to upgrade (Colab Pro):**
- Need >12 hour training
- Want background execution
- Need A100 GPUs (faster)

---

## Key Takeaways

### Llama 2 Specifics

1. **Llama 2 requires special prompt format**: Always use `<s>[INST] {prompt} [/INST] {response} </s>` for best performance.

2. **Chat variant recommended**: Use `Llama-2-7b-chat-hf` (not base model) for conversational tasks.

3. **License acceptance required**: Must accept Meta's license on Hugging Face (5 min approval).

4. **NousResearch mirror available**: Use `NousResearch/Llama-2-7b-chat-hf` if license issues.

5. **7B fits free Colab**: With QLoRA, 7B model trains comfortably in 15GB VRAM.

### QLoRA Configuration

6. **4-bit NF4 optimal**: `bnb_4bit_quant_type="nf4"` provides best accuracy/memory trade-off.

7. **Double quantization essential**: Saves 400MB with no accuracy loss.

8. **FP16 compute dtype**: Use `bnb_4bit_compute_dtype=torch.float16` for 2× speedup.

9. **Memory breakdown**: 3.5GB (model) + 0.1GB (LoRA) + 2GB (activations) = 5.6GB total.

10. **Rank 8 sweet spot**: Balances capacity and speed; adjust based on task complexity.

### Dataset Preparation

11. **1K examples sufficient**: For demonstration; use 5K-10K for production.

12. **Format conversion critical**: Convert to Llama 2 format; wrong format degrades performance 10-15%.

13. **Shuffle before training**: Prevents order bias in learning.

14. **Verify tokenization**: Check token counts don't exceed 4096 (context limit).

15. **Multilingual support**: Guanaco includes multiple languages (test in your target language).

### Training Configuration

16. **Batch size 1 mandatory**: Free Colab can't handle larger batches; use gradient accumulation.

17. **Gradient accumulation simulates large batches**: 4 steps = effective batch size 4.

18. **Learning rate 2e-4 standard**: 10× higher than full fine-tuning (LoRA needs stronger updates).

19. **8-bit Adam essential**: `paged_adamw_8bit` saves ~4GB optimizer memory.

20. **1 epoch in 30 minutes**: On 1K examples with T4 GPU; scales linearly with data size.

### Training Process

21. **SFTTrainer simplifies workflow**: Designed for instruction tuning (use over standard Trainer).

22. **Monitor loss trajectory**: Should decrease from ~2.5 to <1.0 for good convergence.

23. **Save checkpoints frequently**: Free Colab can disconnect; save after each epoch.

24. **FP16 training 2× faster**: Enable mixed precision for speed boost.

25. **Warmup prevents instability**: 50 steps warmup stabilizes early training.

### Model Evaluation

26. **Compare base vs. fine-tuned**: Qualitative comparison shows improvement clearly.

27. **Test diverse queries**: Ensure model generalizes beyond training distribution.

28. **Generation parameters matter**: Use temperature=0.7, top_p=0.9, repetition_penalty=1.1.

29. **Interactive testing valuable**: Chat interface reveals edge cases.

30. **Merge adapters for production**: Eliminates inference latency penalty (~30% faster).

### Deployment

31. **Hugging Face Hub deployment seamless**: `model.push_to_hub()` publishes in one line.

32. **LoRA adapters tiny**: ~16MB vs. 14GB full model (875× smaller download).

33. **Loading from Hub trivial**: `PeftModel.from_pretrained("user/model")` works anywhere.

34. **Model cards auto-generated**: Automatic documentation for community.

35. **Version control built-in**: Hub tracks model versions like Git commits.

### Performance Optimization

36. **Merged models faster**: Combine base + LoRA for single forward pass (180ms vs. 250ms).

37. **4-bit quantization post-merge**: Quantize merged model for deployment (3.5GB).

38. **Batch inference for throughput**: Process multiple queries simultaneously in production.

39. **Cache optimizations**: Use KV-cache for multi-turn conversations (reduce recomputation).

40. **Cloud deployment options**: AWS SageMaker, Hugging Face Inference Endpoints, or custom server.

---

**Next Steps**: In Chapter 23, we'll explore LlamaIndex, an alternative framework to LangChain for building RAG applications with multi-document support and local vector storage.
