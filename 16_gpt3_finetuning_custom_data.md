## GPT-3 Fine-Tuning: Training Custom Classifiers on OpenAI's Cloud Platform

### 1. Concept Overview

#### What Problem Fine-Tuning Solves

Pre-trained models are generalists trained on broad internet data. Fine-tuning specializes them for your specific task:

**The Pre-trained Model Problem**:
```
Task: Classify sports articles (baseball vs hockey)

Pre-trained GPT-3 approach:
- Zero-shot prompt: "Classify this article: [text]"
- Result: 70% accuracy (generic understanding)
- Cost: High token usage per inference

Fine-tuned GPT-3 approach:
- Trained on 1,197 labeled examples
- Result: 95%+ accuracy (specialized knowledge)
- Cost: Lower inference cost, one-time training fee
```

**When to Fine-Tune vs Use Pre-trained**:

| Scenario | Pre-trained | Fine-tuned |
|----------|-------------|------------|
| **Generic tasks** (summarization, translation) | ✅ Use as-is | ❌ Overkill |
| **Domain-specific** (medical, legal classification) | ❌ Poor accuracy | ✅ Required |
| **Consistent format** (always same output structure) | ⚠️ Prompt engineering | ✅ Better reliability |
| **Small dataset** (<100 examples) | ✅ Few-shot prompting | ❌ Insufficient data |
| **Large dataset** (1000+ examples) | ⚠️ Context limits | ✅ Optimal |
| **Budget** | Lower upfront | Higher upfront, lower long-term |

**Why This Matters**:
> "If you want to build production-grade application that time they are suggesting to take their premium model" - Instructor

Fine-tuning enables:
- **Higher accuracy**: Task-specific training beats generic prompts
- **Lower latency**: Smaller models (Ada) can match larger models (Davinci) after fine-tuning
- **Cost reduction**: Fine-tuned Ada ($0.0004/1K tokens) vs Davinci zero-shot ($0.02/1K tokens) = 50x cheaper
- **Consistency**: Trained on your format, outputs match expectations

#### Why OpenAI's Cloud Fine-Tuning Exists

**The Infrastructure Problem**:
```
GPT-3 Base Model:
- 175 billion parameters
- Requires 350GB+ GPU memory
- Training: 10,000+ V100 GPUs, weeks of compute
- Cost: Millions of dollars

Your System:
- Consumer GPU: 8-24GB memory
- ❌ Cannot load model
- ❌ Cannot train
- ❌ Cannot serve at scale
```

**OpenAI's Solution**:
```python
# All computation happens on OpenAI's servers
openai.FineTune.create(
    training_file="sports_train.jsonl",
    model="ada"  # 350M parameters, not 175B
)

# No local GPU needed!
# No model download needed!
# Pay only for training time
```

**Cloud Training Benefits**:
1. **No hardware requirements**: Works from Google Colab free tier
2. **Scalable infrastructure**: OpenAI handles distributed training
3. **Managed service**: Automatic checkpointing, early stopping, monitoring
4. **Model hosting**: Inference runs on OpenAI's optimized infrastructure

### 2. Core Theory

#### GPT-3 Model Family Hierarchy

OpenAI offers 4 base models for fine-tuning, trading off capability vs cost:

| Model | Parameters | Use Case | Training Cost | Inference Cost |
|-------|-----------|----------|---------------|----------------|
| **Ada** | 350M | Classification, simple tasks | $0.0004/1K tokens | $0.0004/1K tokens |
| **Babbage** | 1.3B | Moderate complexity | $0.0006/1K tokens | $0.0005/1K tokens |
| **Curie** | 6.7B | Complex language understanding | $0.003/1K tokens | $0.002/1K tokens |
| **Davinci** | 175B | Highest quality (rarely fine-tuned) | $0.03/1K tokens | $0.12/1K tokens |

**Model Selection Strategy**:
```
Decision Tree:

Start with Ada:
├─ Accuracy sufficient? → ✅ Use Ada (cheapest)
├─ Needs better understanding? → Try Babbage
│   ├─ Accuracy improved? → ✅ Use Babbage
│   └─ Still insufficient? → Try Curie
│       ├─ Accuracy sufficient? → ✅ Use Curie
│       └─ Still insufficient? → ⚠️ Rethink problem (more data? better features?)

Davinci fine-tuning:
└─ Almost never needed (pre-trained Davinci with prompts usually better)
```

**Instructor's Recommendation**:
> "First of all try to use the existing model, the pre-trained model... try to use that model and try to see whether your model is able to give the correct summary or not. If it is able to give the correct summary then why you need to do fine tuning? But if your data is little bit different... that time what you can do, you can perform fine tuning."

#### Fine-Tuning Architecture: Transfer Learning

```
┌─────────────────────────────────────────────────────────────┐
│                    FINE-TUNING PROCESS                       │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  [1] Pre-trained Base Model (Ada)                           │
│      ↓ Trained on internet data (books, websites, code)     │
│      ↓ General language understanding                       │
│      350M parameters frozen                                  │
│                                                              │
│  [2] Your Custom Dataset                                    │
│      ↓ 20 Newsgroups: Baseball (597) + Hockey (600)         │
│      ↓ Format: {"prompt": "...", "completion": "baseball"}  │
│                                                              │
│  [3] Fine-Tuning (Transfer Learning)                        │
│      ↓ Adjust top layers for your task                      │
│      ↓ Epochs: 4-8 (automatic early stopping)               │
│      ↓ Learning rate: Auto-tuned by OpenAI                  │
│                                                              │
│  [4] Fine-Tuned Model                                       │
│      ✓ Retains general language knowledge                   │
│      ✓ Specialized for sports classification                │
│      ✓ Model ID: ada:ft-org-name:sports-2024-12-26          │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

**Transfer Learning Benefits**:
- Start from pre-trained weights (not random initialization)
- Requires 100-1000x less data than training from scratch
- Faster convergence (hours vs weeks)
- Better generalization (leverages internet-scale pre-training)

#### Prompt-Completion Format Specification

OpenAI's fine-tuning requires structured JSONL (JSON Lines) format:

**Required Structure**:
```jsonl
{"prompt": "Classify this article: [text]", "completion": " baseball"}
{"prompt": "Classify this article: [text]", "completion": " hockey"}
```

**Critical Requirements**:
1. **One JSON object per line** (not a JSON array)
2. **Completion starts with space**: `" baseball"` not `"baseball"`
3. **Consistent prompt format**: Same template for all examples
4. **Clear separation**: Use `\n\n###\n\n` as prompt-completion separator

**Data Preparation Pipeline**:
```python
from sklearn.datasets import fetch_20newsgroups

# Load data
categories = ['rec.sport.baseball', 'rec.sport.hockey']
data = fetch_20newsgroups(subset='train', categories=categories)

# Create DataFrame
import pandas as pd
df = pd.DataFrame({
    'prompt': data.data,
    'completion': [cat.replace('rec.sport.', '') for cat in data.target_names[data.target]]
})

# Clean target names
# Before: "rec.sport.baseball" → After: "baseball"

# Save as JSONL
df.to_json('sports_data.jsonl', orient='records', lines=True)
```

**OpenAI's Data Preparation Tool**:
```bash
openai tools fine_tunes.prepare_data -f sports_data.jsonl -q

# Automatic checks:
# ✓ Format validation (JSONL structure)
# ✓ Duplicate detection
# ✓ Train/validation split (90/10)
# ✓ Token count analysis
# ✓ Completion space prefix verification

# Outputs:
# - sports_data_prepared_train.jsonl
# - sports_data_prepared_valid.jsonl
```

#### Training Process and Hyperparameters

**Fine-Tuning API Call**:
```python
import openai
import os

openai.api_key = os.getenv("OPENAI_API_KEY")

# Create fine-tuning job
response = openai.FineTune.create(
    training_file="file-abc123",  # Upload ID from files API
    validation_file="file-def456",
    model="ada",
    n_epochs=4,  # Optional: default auto-determined
    batch_size=None,  # Auto-tuned by OpenAI
    learning_rate_multiplier=None,  # Auto-tuned
    prompt_loss_weight=0.01,  # Weight for prompt tokens in loss
    compute_classification_metrics=True,  # Calculate accuracy
    classification_n_classes=2,  # Binary classification
    suffix="sports-classifier"  # Custom model name suffix
)

# Job ID for monitoring
fine_tune_id = response['id']
```

**Training Metrics**:
```
Epoch 1/4: Loss=0.48, Accuracy=0.85
Epoch 2/4: Loss=0.23, Accuracy=0.92
Epoch 3/4: Loss=0.15, Accuracy=0.95
Epoch 4/4: Loss=0.12, Accuracy=0.96

Early stopping not triggered (could continue)
Best checkpoint: Epoch 4
```

**Cost Calculation**:
```
Dataset: 1,197 examples
Average tokens per example: 200
Total training tokens: 1,197 × 200 = 239,400

Epochs: 4
Total tokens processed: 239,400 × 4 = 957,600

Ada training cost: 957,600 ÷ 1,000 × $0.0004 = $0.38

Validation: ~20K tokens × 4 epochs = $0.03

Total training cost: ~$0.41 (one-time)
```

### 3. Practical Examples

#### Use Case 1: Sports Classification (Complete Walkthrough)

**Step 1: Environment Setup**

```python
# requirements.txt
openai==0.28
scikit-learn
pandas

# Install
!pip install -r requirements.txt

# Import libraries
import openai
import pandas as pd
from sklearn.datasets import fetch_20newsgroups
import os
from dotenv import load_dotenv

# Load API key
load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")
```

**Step 2: Data Loading and Exploration**

```python
# Fetch 20 Newsgroups dataset
categories = ['rec.sport.baseball', 'rec.sport.hockey']
newsgroups_train = fetch_20newsgroups(
    subset='train',
    categories=categories,
    remove=('headers', 'footers', 'quotes')
)

# Explore data
print(f"Total examples: {len(newsgroups_train.data)}")
print(f"Categories: {newsgroups_train.target_names}")

# First example
print("\n--- Example Article ---")
print(newsgroups_train.data[0][:300])
print(f"\nLabel: {newsgroups_train.target_names[newsgroups_train.target[0]]}")

# Class distribution
import numpy as np
unique, counts = np.unique(newsgroups_train.target, return_counts=True)
print("\n--- Class Distribution ---")
for cat, count in zip(newsgroups_train.target_names, counts):
    print(f"{cat}: {count} examples")

# Output:
# Total examples: 1197
# rec.sport.baseball: 597 examples
# rec.sport.hockey: 600 examples
# ✓ Balanced dataset
```

**Step 3: Data Preparation**

```python
# Create DataFrame
data_list = []
for text, label in zip(newsgroups_train.data, newsgroups_train.target):
    completion = newsgroups_train.target_names[label].replace('rec.sport.', '')
    data_list.append({
        'prompt': text,
        'completion': f' {completion}'  # Space prefix required!
    })

df = pd.DataFrame(data_list)

# Save as JSONL
df.to_json('sports_data.jsonl', orient='records', lines=True)
print(f"Saved {len(df)} examples to sports_data.jsonl")

# Verify JSONL format
with open('sports_data.jsonl', 'r') as f:
    first_line = f.readline()
    print("\n--- First JSONL Entry ---")
    print(first_line[:200])
```

**Step 4: Prepare Data with OpenAI Tool**

```bash
# Run OpenAI's data preparation tool
openai tools fine_tunes.prepare_data -f sports_data.jsonl -q

# Tool performs:
# 1. Format validation
# 2. Duplicate removal
# 3. Train/validation split (90/10)
# 4. Token counting
# 5. Creates optimized files:
#    - sports_data_prepared_train.jsonl (1077 examples)
#    - sports_data_prepared_valid.jsonl (120 examples)

# Output:
# Analyzing...
# ✓ Your data will be split into training and validation
# ✓ Found 1197 examples
# ✓ Train: 1077, Validation: 120
# ✓ Average tokens per example: 187
# ✓ Estimated cost: $0.40
```

**Step 5: Upload Files and Create Fine-Tuning Job**

```python
# Upload training file
train_response = openai.File.create(
    file=open("sports_data_prepared_train.jsonl", "rb"),
    purpose='fine-tune'
)
train_file_id = train_response['id']
print(f"Training file ID: {train_file_id}")

# Upload validation file
valid_response = openai.File.create(
    file=open("sports_data_prepared_valid.jsonl", "rb"),
    purpose='fine-tune'
)
valid_file_id = valid_response['id']
print(f"Validation file ID: {valid_file_id}")

# Create fine-tuning job
fine_tune_response = openai.FineTune.create(
    training_file=train_file_id,
    validation_file=valid_file_id,
    model="ada",
    n_epochs=4,
    compute_classification_metrics=True,
    classification_n_classes=2,
    suffix="sports-classifier-20241226"
)

fine_tune_id = fine_tune_response['id']
print(f"\n✓ Fine-tuning job created: {fine_tune_id}")
print("Training will take 10-30 minutes...")
```

**Step 6: Monitor Training Progress**

```python
# Stream training events
import time

print("\n--- Training Progress ---")
events = openai.FineTune.stream_events(fine_tune_id)

for event in events:
    print(f"[{event['created_at']}] {event['message']}")
    
# Sample output:
# [2024-12-26 10:15:30] Created fine-tune: ft-abc123
# [2024-12-26 10:16:00] Fine-tune started
# [2024-12-26 10:20:00] Completed epoch 1/4: loss=0.48, accuracy=0.85
# [2024-12-26 10:24:00] Completed epoch 2/4: loss=0.23, accuracy=0.92
# [2024-12-26 10:28:00] Completed epoch 3/4: loss=0.15, accuracy=0.95
# [2024-12-26 10:32:00] Completed epoch 4/4: loss=0.12, accuracy=0.96
# [2024-12-26 10:33:00] Fine-tune succeeded

# Check status
status = openai.FineTune.retrieve(fine_tune_id)
fine_tuned_model = status['fine_tuned_model']
print(f"\n✓ Fine-tuned model: {fine_tuned_model}")
```

**Step 7: Retrieve and Use Fine-Tuned Model**

```python
# Get model name
fine_tune = openai.FineTune.retrieve(fine_tune_id)
model_name = fine_tune['fine_tuned_model']
# Example: "ada:ft-org-name:sports-classifier-20241226"

# Test inference
test_prompt = """
Subject: Re: Baseball Game
The Yankees had an amazing game yesterday. 
Aaron Judge hit two home runs in the ninth inning.
"""

response = openai.Completion.create(
    model=model_name,
    prompt=test_prompt,
    max_tokens=1,
    temperature=0
)

prediction = response['choices'][0]['text'].strip()
print(f"Prediction: {prediction}")  # Output: "baseball"

# Batch predictions
test_articles = [
    "The Maple Leafs won the Stanley Cup...",
    "Home run derby at Yankee Stadium...",
    "NHL playoff highlights from last night..."
]

for article in test_articles:
    response = openai.Completion.create(
        model=model_name,
        prompt=article,
        max_tokens=1,
        temperature=0
    )
    print(f"Article: {article[:50]}...")
    print(f"Prediction: {response['choices'][0]['text'].strip()}\n")

# Output:
# Article: The Maple Leafs won the Stanley Cup...
# Prediction: hockey
#
# Article: Home run derby at Yankee Stadium...
# Prediction: baseball
#
# Article: NHL playoff highlights from last night...
# Prediction: hockey
```

#### Use Case 2: Evaluation and Metrics

```python
# Download training metrics
results = openai.FineTune.retrieve(fine_tune_id)

# Plot training curves
import matplotlib.pyplot as plt

metrics_df = pd.DataFrame(results['events'])
metrics_df = metrics_df[metrics_df['message'].str.contains('Completed epoch')]

# Extract epoch and loss
epochs = []
losses = []
accuracies = []

for msg in metrics_df['message']:
    # Parse: "Completed epoch 2/4: loss=0.23, accuracy=0.92"
    parts = msg.split(':')
    epoch = int(parts[0].split(' ')[2].split('/')[0])
    metrics = parts[1].split(',')
    loss = float(metrics[0].split('=')[1])
    acc = float(metrics[1].split('=')[1])
    
    epochs.append(epoch)
    losses.append(loss)
    accuracies.append(acc)

# Plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(epochs, losses, marker='o')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title('Training Loss')
ax1.grid(True)

ax2.plot(epochs, accuracies, marker='o', color='green')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy')
ax2.set_title('Training Accuracy')
ax2.grid(True)

plt.tight_layout()
plt.savefig('training_metrics.png')
print("✓ Saved metrics plot")
```

#### Use Case 3: Multimodal Extensions (Whisper & DALL-E)

While fine-tuning focuses on text, OpenAI offers other specialized models:

**Whisper (Speech-to-Text)**:
```python
# Audio transcription
audio_file = open("meeting_recording.mp3", "rb")

transcript = openai.Audio.transcribe(
    model="whisper-1",
    file=audio_file,
    language="en"  # Optional: auto-detected if omitted
)

print(transcript['text'])

# Translation (any language → English)
transcript_en = openai.Audio.translate(
    model="whisper-1",
    file=audio_file
)
print(transcript_en['text'])
```

**DALL-E (Text-to-Image)**:
```python
# Image generation
response = openai.Image.create(
    prompt="A dog playing baseball in a stadium, photorealistic",
    n=1,
    size="1024x1024"
)

image_url = response['data'][0]['url']
print(f"Generated image: {image_url}")

# Image variation
response = openai.Image.create_variation(
    image=open("original_photo.png", "rb"),
    n=2,
    size="512x512"
)
```

### 4. Trade-offs & Pitfalls

#### Decision Matrix: When to Fine-Tune

| Factor | Use Pre-trained + Prompts | Fine-Tune |
|--------|-------------------------|-----------|
| **Data availability** | <100 examples | 100-10,000+ examples |
| **Task complexity** | Simple, well-defined | Nuanced, domain-specific |
| **Output consistency** | Variable acceptable | Strict format required |
| **Budget** | Low upfront, high per-request | High upfront, low per-request |
| **Latency** | Higher (larger models) | Lower (can use Ada) |
| **Maintenance** | Easy (change prompts) | Complex (retrain for updates) |

**Cost Comparison Example** (1M inferences):
```
Scenario: Binary classification

Pre-trained Davinci + prompt engineering:
- Prompt: 50 tokens
- Completion: 5 tokens
- Cost: 55 tokens × $0.02/1K × 1M = $1,100

Fine-tuned Ada:
- Prompt: 50 tokens
- Completion: 1 token
- Training: $0.40 (one-time)
- Inference: 51 tokens × $0.0004/1K × 1M = $20.40
- Total: $20.80

Savings: $1,079.20 (98% reduction)
```

#### Common Pitfall 1: Insufficient Training Data

**Problem**:
```python
# Only 50 examples
df = pd.DataFrame({
    'prompt': [...],  # 50 articles
    'completion': [...]
})

# Fine-tuning job succeeds but overfits
# Validation accuracy: 95%
# Test accuracy: 62% ❌
```

**Solution**:
- Minimum 100 examples per class
- Ideally 500-1000+ for production
- Use data augmentation if needed:
  - Paraphrasing
  - Back-translation
  - Synthetic generation

#### Common Pitfall 2: Inconsistent Prompt Format

**Problem**:
```jsonl
{"prompt": "Classify: [text]", "completion": " baseball"}
{"prompt": "What sport is this? [text]", "completion": " hockey"}
{"prompt": "[text]", "completion": " baseball"}
```

**Impact**: Model can't learn consistent pattern, accuracy drops 20-30%.

**Solution**:
```python
# Use template
template = "Classify this sports article:\n\n{text}\n\n###\n\n"

df['prompt'] = df['text'].apply(lambda x: template.format(text=x))
```

#### Common Pitfall 3: Wrong Model Selection

**Problem**:
```python
# Using Davinci for simple classification
openai.FineTune.create(
    training_file="...",
    model="davinci"  # Overkill!
)

# Training cost: $120
# Inference: $0.12/1K tokens
```

**Solution**:
```python
# Start with Ada
model="ada"  # $0.40 training, $0.0004/1K inference

# Upgrade only if accuracy insufficient
# Ada (85%) → Babbage (89%) → Curie (92%)
```

#### Common Pitfall 4: Not Using Validation Set

**Problem**:
```python
# All data in training, no validation
openai.FineTune.create(
    training_file="all_data.jsonl",
    validation_file=None  # ❌ Can't detect overfitting
)
```

**Impact**: No early stopping, wastes epochs, potential overfitting.

**Solution**:
```python
# Always split data
from sklearn.model_selection import train_test_split

train_df, valid_df = train_test_split(df, test_size=0.1, stratify=df['completion'])

# OpenAI's tool does this automatically
openai tools fine_tunes.prepare_data -f data.jsonl -q
```

#### Pitfall 5: Ignoring Token Limits

**Problem**:
```python
# Articles with 5000+ tokens
df['prompt'] = very_long_articles  # ❌ Truncated or rejected
```

**Limits**:
- Ada/Babbage: 2048 tokens max
- Curie/Davinci: 4096 tokens max

**Solution**:
```python
import tiktoken

encoder = tiktoken.encoding_for_model("ada")

def truncate_text(text, max_tokens=1800):
    tokens = encoder.encode(text)
    if len(tokens) > max_tokens:
        tokens = tokens[:max_tokens]
    return encoder.decode(tokens)

df['prompt'] = df['text'].apply(truncate_text)
```

### 5. Mental Models

**The Apprenticeship Analogy**:
- **Pre-trained model**: University graduate with general knowledge
- **Fine-tuning**: Apprenticeship in your specific company/domain
- **Few-shot prompting**: On-the-job instructions
- **Zero-shot**: Asking graduate to do task with no guidance

**The Specialization Pyramid**:
```
          ╱╲
         ╱  ╲  Fine-tuned (Specialist)
        ╱    ╲  - Domain expert
       ╱──────╲  - Consistent format
      ╱        ╲
     ╱          ╲ Few-shot (Experienced)
    ╱            ╲ - Given examples
   ╱──────────────╲ - Adapts quickly
  ╱                ╲
 ╱                  ╲ Pre-trained (Generalist)
╱────────────────────╲ - Broad knowledge
                       - Flexible but generic
```

**The Cost-Accuracy Trade-off**:
Think of models like transportation options:
- **Ada**: Bicycle (cheap, efficient for short distances, fine-tuned for your route)
- **Babbage**: Motorcycle (more power, moderate cost)
- **Curie**: Car (comfortable, higher cost)
- **Davinci**: Private jet (overkill for most trips)

**The Training-Inference Balance**:
- Fine-tuning: High upfront investment (building infrastructure)
- Inference: Low ongoing cost (using infrastructure)
- Pre-trained: Pay-per-use (renting each time)

**The Data Quality Metaphor**:
```
Garbage in → Garbage out

Quality training data:
├─ Clean (no noise, duplicates)
├─ Representative (covers real distribution)
├─ Balanced (equal class samples)
├─ Sufficient (100+ per class)
└─ Consistent (same format/style)

= Quality fine-tuned model
```

### 6. Key Takeaways

1. **Fine-tuning is transfer learning**: Start from pre-trained weights, adapt to your task with 100-1000x less data than training from scratch.

2. **Always try pre-trained first**: "If the model is able to give correct output, why you need to do fine tuning?" Test GPT-3.5 with good prompts before investing in fine-tuning.

3. **Ada is the sweet spot**: For 80% of tasks, fine-tuned Ada ($0.0004/1K) matches or exceeds pre-trained Davinci ($0.02/1K) at 98% lower cost.

4. **Prompt-completion format is critical**: Use consistent templates, space-prefix completions (`" baseball"`), validate with OpenAI's preparation tool.

5. **Minimum 100 examples per class**: More is better, but 500-1000+ per class for production reliability.

6. **Cloud training eliminates hardware barriers**: No GPU needed, works from Google Colab, OpenAI handles distributed training infrastructure.

7. **JSONL is the required format**: One JSON object per line, not a JSON array. Use `to_json(orient='records', lines=True)`.

8. **Validation sets prevent overfitting**: Always split 90/10, enables early stopping, monitors generalization.

9. **Training takes 10-30 minutes**: For 1000 examples on Ada. Scale accordingly for larger datasets or models.

10. **Model ID is unique**: Format `ada:ft-org-name:suffix-YYYY-MM-DD-HH-MM-SS`. Save it for inference.

11. **Fine-tuned models are private**: Only accessible via your API key, not shared with other users.

12. **Cost scales with tokens × epochs**: 1000 examples × 200 tokens × 4 epochs × $0.0004/1K = $0.32 for Ada.

13. **Inference is fast and cheap**: Fine-tuned Ada processes 1M classifications for $20 vs $1,100 for Davinci zero-shot.

14. **Update strategy matters**: New data requires retraining from scratch (can't incrementally fine-tune existing model yet).

15. **Multimodal alternatives exist**: Whisper (speech), DALL-E (images), but text fine-tuning is most mature and cost-effective.
