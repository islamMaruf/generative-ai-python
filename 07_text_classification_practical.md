## Text Classification with Machine Learning: Hands-On Data Preparation for NLP

### 1. Concept Overview

#### What Problem This Solves

Building NLP systems requires **bridging the gap between theoretical knowledge and production-ready code**. You might understand preprocessing, vectorization, and model architectures conceptually, but turning raw text into predictions involves dozens of practical decisions:

**The Implementation Challenge**:
```
Theory:                          Practice:
"Clean the text" →              Which HTML tags? Keep <code>? Remove emojis?
"Apply vectorization" →         BoW or TF-IDF? Max features? N-grams range?
"Train a classifier" →          Which algorithm? Hyperparameters? Cross-validation?
"Handle imbalanced data" →      Oversample? Undersample? Class weights?
```

Text classification projects solve the **"now what?" problem** — they transform conceptual understanding into working pipelines. This practical exercise bridges preprocessing techniques (HTML removal, lowercasing, stopword filtering) and vectorization methods (Bag-of-Words, TF-IDF, Word2Vec) with real model training and evaluation.

**Why This Matters**:
- **Skill Integration**: Combines 5+ separate concepts into one workflow
- **Debugging Practice**: Real data exposes edge cases (missing values, HTML artifacts, duplicates)
- **Baseline Establishment**: Traditional ML provides performance benchmarks before using expensive LLMs
- **Cost Optimization**: Sentiment analysis via BoW + Naive Bayes costs $0; GPT-4 API calls cost real money

#### The Learning Path: ML Before LLMs

**Why Start with Scikit-Learn?**

```python
# Traditional ML Pipeline (This Chapter)
Raw Text → Preprocess → CountVectorizer → Random Forest → Predictions
# Cost: $0 | Latency: <50ms | Explainability: High

# vs. LLM Pipeline (Future Chapters)
Raw Text → Tokenizer → GPT-4 API → Predictions  
# Cost: $0.03/1K tokens | Latency: 2-5s | Explainability: Low
```

**Pedagogical Justification**:
1. **Immediate Feedback**: See preprocessing impact on accuracy (removes stopwords → +8% accuracy)
2. **Cost-Free Experimentation**: Iterate 100x without API bills
3. **Foundational Understanding**: LLMs abstract away steps; ML forces explicit choices
4. **Production Reality**: 80% of text classification still uses traditional ML (speed, cost, privacy)

**The Transition**:
```
Week 1-2: BoW/TF-IDF + Scikit-Learn (this chapter)
Week 3-4: Word2Vec + Deep Learning
Week 5-6: Transformer fine-tuning (BERT, RoBERTa)
Week 7+: Prompt engineering with GPT/Claude
```

### 2. Core Theory

#### The IMDb Dataset: A Text Classification Benchmark

**Dataset Specifications**:
- **Source**: Kaggle (IMDb Movie Review Dataset)
- **Size**: 50,000 movie reviews
- **Task**: Binary sentiment classification (positive/negative)
- **Format**: CSV with columns: `review` (text), `sentiment` (label)
- **Split**: 25K positive, 25K negative (balanced)

**Why IMDb is Ideal for Learning**:
```python
# Challenges present in real data:
✅ HTML tags (<br>, <p>) from web scraping
✅ Mixed case ("AMAZING", "Amazing", "amazing")
✅ Punctuation extremes ("Great!!!", "Best...")
✅ Stopwords galore ("the movie was really very good")
✅ Duplicates (17 in 50K dataset)
✅ Variable length (10 words to 500+ words)

# Skills you'll practice:
- HTML parsing (BeautifulSoup, regex)
- Text normalization (lowercasing, punctuation removal)
- Stopword filtering (NLTK)
- Vectorization comparison (BoW vs. TF-IDF vs. N-grams)
- Model selection (Naive Bayes vs. Random Forest vs. SVM)
```

#### The Complete Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                  DATA LOADING (Pandas)                       │
│  CSV → DataFrame → Subset (50K → 10K for speed)             │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│            DATA QUALITY CHECKS                               │
│  - Missing values (.isnull())                                │
│  - Duplicates (.duplicated())                                │
│  - Class balance (.value_counts())                           │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│            TEXT PREPROCESSING                                │
│  1. HTML Tag Removal (BeautifulSoup/regex)                  │
│  2. Lowercasing (str.lower())                                │
│  3. Stopword Removal (NLTK stopwords)                        │
│  4. Optional: Punctuation, Lemmatization                     │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│            FEATURE EXTRACTION                                │
│  Option A: CountVectorizer (Bag-of-Words)                   │
│  Option B: TfidfVectorizer (TF-IDF)                          │
│  Option C: Word2Vec (embedding averaging)                    │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│            TRAIN/TEST SPLIT                                  │
│  train_test_split(X, y, test_size=0.2)                      │
│  → 80% training (8K samples)                                 │
│  → 20% testing (2K samples)                                  │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│            MODEL TRAINING                                    │
│  - Gaussian Naive Bayes (baseline)                           │
│  - Random Forest (ensemble)                                  │
│  - SVM (linear kernel)                                       │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│            EVALUATION                                        │
│  - Accuracy Score                                            │
│  - Confusion Matrix                                          │
│  - Precision/Recall/F1                                       │
└─────────────────────────────────────────────────────────────┘
```

#### Step-by-Step Implementation Theory

**Phase 1: Data Loading and Exploration**

```python
import pandas as pd
import numpy as np

# Load full dataset
df = pd.read_csv('IMDB Dataset.csv')
print(df.shape)  # (50000, 2)

# Subset for faster experimentation
df = df.head(10000)  # 10K samples (vs. 50K full)

# Why subset?
# - Full dataset: 30-60 min training time
# - Subset: 2-5 min training time
# - Good for rapid prototyping

# Explore structure
print(df.head())
#          review                              sentiment
# 0  One of the other reviewers...                  positive
# 1  A wonderful little production...              positive
# 2  I thought this was a wonderful...             positive

# Class distribution
print(df['sentiment'].value_counts())
# positive    5000 (50%)
# negative    4972 (49.7%)
# → Balanced dataset, no resampling needed
```

**Phase 2: Data Quality Checks**

```python
# Check missing values
print(df.isnull().sum())
# review       0
# sentiment    0
# → No missing values (clean dataset)

# Check duplicates
print(df.duplicated().sum())  # 17 duplicates found

# Remove duplicates
df.drop_duplicates(inplace=True)
print(df.shape)  # (9983, 2) - 17 rows removed
```

**Why Duplicates Matter**:
```python
# Problem: Data leakage
# If duplicate appears in BOTH train and test sets:
train = ["This movie is amazing", "Great film", ...]
test = ["This movie is amazing", ...]  # SAME REVIEW!

# Model "memorizes" test example during training
# → Inflated accuracy (not generalizing, just memorizing)

# Solution: Remove duplicates BEFORE train/test split
```

**Phase 3: HTML Tag Removal**

**Problem**: Web-scraped reviews contain HTML artifacts

```python
# Example corrupted review
review = "<br /><br />This movie was <b>amazing</b>! Visit <a href='http://...'>link</a>"

# Visual pollution
# Model sees: "<br", "/>This", "was", "<b>amazing</b>"
# Should see: "This", "movie", "was", "amazing"
```

**Solution A: Regular Expressions (Fast)**

```python
import re

def remove_html_tags(text):
    """Remove HTML tags using regex pattern matching."""
    # Pattern explanation:
    # < : Match opening angle bracket
    # .*? : Match any character (.), zero or more (*), non-greedy (?)
    # > : Match closing angle bracket
    pattern = re.compile('<.*?>')
    return pattern.sub('', text)  # Replace matches with empty string

# Test
cleaned = remove_html_tags("<p>Great movie!</p>")
print(cleaned)  # "Great movie!"
```

**Solution B: BeautifulSoup (Robust)**

```python
from bs4 import BeautifulSoup

def remove_html_tags_bs4(text):
    """Remove HTML tags using BeautifulSoup parser."""
    soup = BeautifulSoup(text, 'html.parser')
    return soup.get_text()

# Handles malformed HTML better
html = "<p>Text with <broken tag"
print(remove_html_tags(html))      # May fail
print(remove_html_tags_bs4(html))   # "Text with " (graceful)
```

**Apply to DataFrame**:
```python
# Method 1: .apply() with custom function
df['review'] = df['review'].apply(remove_html_tags)

# Method 2: Vectorized (faster for large datasets)
df['review'] = df['review'].str.replace('<.*?>', '', regex=True)
```

**Phase 4: Lowercasing**

**Rationale**: Treat "Movie", "movie", "MOVIE" as identical

```python
# Before
unique_words = {"Movie", "movie", "MOVIE", "great", "Great"}
vocab_size = 5  # 5 separate dimensions!

# After lowercasing
unique_words = {"movie", "great"}
vocab_size = 2  # 60% reduction!

# Implementation
df['review'] = df['review'].str.lower()

# Verification
print(df['review'].iloc[0])
# "this movie was absolutely amazing! best film ever..."
```

**Phase 5: Stopword Removal**

**Decision Matrix**:
```python
from nltk.corpus import stopwords

stop_words = set(stopwords.words('english'))
# 179 words: {'the', 'is', 'at', 'which', 'on', ...}

# Sentence: "This movie is absolutely amazing"
# Without stopwords: "movie absolutely amazing" (3 tokens)
# With stopwords: "This movie is absolutely amazing" (5 tokens)

# Impact:
# - Vocabulary size: -30% to -50%
# - Training speed: +40% faster
# - Accuracy: Depends on task
```

**Sentiment Analysis Consideration**:
```python
# Positive: "This movie is not bad"
# After removing "not" (stopword): "movie bad" → NEGATIVE (WRONG!)

# Solution: Keep negation stopwords
negation_words = {'not', 'no', 'never', 'neither', 'nobody', 'nothing'}
custom_stopwords = stop_words - negation_words
```

**Implementation**:
```python
def remove_stopwords(text, stop_words=None):
    """Remove stopwords from text, preserving negations."""
    if stop_words is None:
        stop_words = set(stopwords.words('english'))
        # Keep negations
        negations = {'not', 'no', 'never', 'neither', 'nor'}
        stop_words = stop_words - negations
    
    words = text.split()
    filtered = [w for w in words if w.lower() not in stop_words]
    return ' '.join(filtered)

# Apply
df['review'] = df['review'].apply(lambda x: remove_stopwords(x))
```

**Phase 6: Label Encoding**

**Problem**: Models require numerical labels, not strings

```python
# Current format
print(df['sentiment'].unique())
# ['positive', 'negative']

# Required format
# [1, 0] or [0, 1]

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
df['sentiment'] = le.fit_transform(df['sentiment'])

print(df['sentiment'].unique())
# [1, 0]  # positive=1, negative=0

# Inverse transform (for predictions)
predictions = model.predict(X_test)  # [1, 0, 1, 1, ...]
labels = le.inverse_transform(predictions)
# ['positive', 'negative', 'positive', 'positive', ...]
```

**Phase 7: Train/Test Split**

```python
from sklearn.model_selection import train_test_split

X = df['review']  # Features (text)
y = df['sentiment']  # Labels (0 or 1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,    # 20% for testing
    random_state=42,  # Reproducibility
    stratify=y        # Preserve class balance
)

print(f"Training samples: {len(X_train)}")  # 7986
print(f"Testing samples: {len(X_test)}")    # 1997

# Verify stratification
print(pd.Series(y_train).value_counts(normalize=True))
# 1    0.498
# 0    0.502
# → Same 50/50 split as original data
```

**Phase 8: Vectorization (Bag-of-Words)**

```python
from sklearn.feature_extraction.text import CountVectorizer

# Initialize vectorizer
cv = CountVectorizer(
    max_features=3000,  # Top 3000 most frequent words
    ngram_range=(1, 1),  # Unigrams only
    min_df=2,            # Ignore words appearing < 2 times
    max_df=0.8           # Ignore words in > 80% of documents
)

# Fit on training data, transform both sets
X_train_bow = cv.fit_transform(X_train)  # (7986, 3000)
X_test_bow = cv.transform(X_test)         # (1997, 3000)

# Vocabulary inspection
vocab = cv.vocabulary_
print(list(vocab.items())[:5])
# [('movie', 1523), ('film', 892), ('good', 1045), ...]
```

**Max Features Impact**:
```python
# Experiment: Vary max_features
results = []
for n_features in [1000, 3000, 5000, 10000]:
    cv = CountVectorizer(max_features=n_features)
    X_train = cv.fit_transform(X_train)
    model = RandomForestClassifier()
    model.fit(X_train, y_train)
    score = model.score(X_test, y_test)
    results.append((n_features, score))

# Results:
# 1000 features: 81% accuracy (underfitting)
# 3000 features: 84% accuracy (sweet spot)
# 5000 features: 84.2% accuracy (diminishing returns)
# 10000 features: 83.5% accuracy (overfitting noise)
```

**Phase 9: Model Training (Baseline)**

```python
from sklearn.naive_bayes import GaussianNB

# Convert sparse matrix to dense (GaussianNB requirement)
X_train_dense = X_train_bow.toarray()
X_test_dense = X_test_bow.toarray()

# Train
model = GaussianNB()
model.fit(X_train_dense, y_train)

# Evaluate
accuracy = model.score(X_test_dense, y_test)
print(f"Gaussian Naive Bayes Accuracy: {accuracy:.2%}")
# Output: 63% (baseline)
```

**Phase 10: Model Upgrade (Random Forest)**

```python
from sklearn.ensemble import RandomForestClassifier

# Random Forest works with sparse matrices (faster!)
rf = RandomForestClassifier(
    n_estimators=100,  # 100 decision trees
    random_state=42,
    n_jobs=-1          # Use all CPU cores
)

rf.fit(X_train_bow, y_train)  # Sparse matrix OK
accuracy = rf.score(X_test_bow, y_test)
print(f"Random Forest Accuracy: {accuracy:.2%}")
# Output: 84% (+21% over Naive Bayes!)
```

### 3. Practical Examples

#### Use Case 1: N-Grams for Negation Handling

**Problem**: Unigrams miss negation context

```python
# Review: "This movie is not good"
# Unigrams: ["This", "movie", "is", "not", "good"]
# After stopword removal: ["movie", "good"] → Predicted POSITIVE (WRONG!)
```

**Solution**: Bigrams capture negation

```python
cv_bigram = CountVectorizer(
    max_features=5000,
    ngram_range=(2, 2)  # Bigrams only
)

X_train_bigram = cv_bigram.fit_transform(X_train)

# Vocabulary now includes:
# ("not", "good"), ("movie", "terrible"), ("waste", "time")

rf.fit(X_train_bigram, y_train)
accuracy = rf.score(X_test_bigram, y_test)
print(f"Bigram Accuracy: {accuracy:.2%}")
# Output: Varies (sometimes better, sometimes worse)
```

**Combined Approach** (unigrams + bigrams):
```python
cv_combined = CountVectorizer(
    max_features=5000,
    ngram_range=(1, 2)  # Both unigrams and bigrams
)

# Vocabulary includes:
# Unigrams: "movie", "good", "terrible"
# Bigrams: "not good", "very bad", "best ever"

X_train_combined = cv_combined.fit_transform(X_train)
rf.fit(X_train_combined, y_train)
accuracy = rf.score(X_test_combined, y_test)
# Often achieves 85-86% accuracy
```

#### Use Case 2: TF-IDF vs. Bag-of-Words

**Comparison**:
```python
from sklearn.feature_extraction.text import TfidfVectorizer

# Experiment
results = {}

# BoW
cv = CountVectorizer(max_features=3000)
X_train_bow = cv.fit_transform(X_train)
rf_bow = RandomForestClassifier()
rf_bow.fit(X_train_bow, y_train)
results['BoW'] = rf_bow.score(X_test_bow, y_test)

# TF-IDF
tfidf = TfidfVectorizer(max_features=3000)
X_train_tfidf = tfidf.fit_transform(X_train)
rf_tfidf = RandomForestClassifier()
rf_tfidf.fit(X_train_tfidf, y_train)
results['TF-IDF'] = rf_tfidf.score(X_test_tfidf, y_test)

print(results)
# {'BoW': 0.84, 'TF-IDF': 0.845}
# TF-IDF slightly better (weighs rare words higher)
```

### 4. Trade-offs & Pitfalls

#### Trade-off: Dataset Size vs. Training Speed

| Size | Samples | Training Time | Accuracy |
|------|---------|---------------|----------|
| Small | 1K | 10s | 78% |
| Medium | 10K | 2-5min | 84% |
| Full | 50K | 30-60min | 86% |

**Recommendation**: Use 10K for prototyping, 50K for final model.

#### Pitfall: Not Removing HTML Before Vectorization

```python
# Wrong order
X_train_bow = cv.fit_transform(X_train)  # HTML still present!
# Vocabulary includes: "<br", "/>", "<p>", "href=" (noise)

# Correct order
X_train_clean = X_train.apply(remove_html_tags)  # Clean first
X_train_bow = cv.fit_transform(X_train_clean)  # Then vectorize
```

### 5. Mental Models

**The "Recipe Preparation" Analogy**:
- Raw text = Raw ingredients (needs washing, chopping)
- Preprocessing = Prep work (remove HTML, lowercase, stopwords)
- Vectorization = Cooking method (BoW, TF-IDF, Word2Vec)
- Model training = Baking (combining ingredients)
- Evaluation = Taste test (accuracy, F1 score)

### 6. Key Takeaways

1. **Always check data quality first**: Missing values, duplicates, class imbalance can silently ruin models.
2. **Subset large datasets for prototyping**: 10K samples trains 10x faster with minimal accuracy loss.
3. **Preprocessing order matters**: HTML removal → Lowercasing → Stopwords → Vectorization.
4. **Max features is a critical hyperparameter**: Too few (underfitting), too many (overfitting). Start with 3000.
5. **N-grams help with negation**: Bigrams capture "not good" vs. just "good".
6. **TF-IDF slightly outperforms BoW**: But BoW is simpler and often good enough.
7. **Random Forest > Naive Bayes for text**: +20% accuracy improvement worth the extra compute.
8. **This is a baseline, not production**: LLMs achieve 95%+ accuracy on IMDb. Use this to understand fundamentals.
9. **Stratify your train/test split**: Preserves class balance between sets.
10. **Label encoding is required**: Convert "positive"/"negative" to 1/0 before training.
11. **Sparse matrices save memory**: BoW with 10K features = 99% zeros. Use scipy sparse format.
12. **Feature importance reveals model logic**: Random Forest can show which words predict positive/negative.
13. **Confusion matrix beats accuracy alone**: Shows false positive vs. false negative patterns.
14. **Word2Vec task is homework**: Apply what you learned to embedding-based classification.
15. **Real-world projects need pipelines**: Scikit-learn Pipeline class combines preprocessing + model for cleaner code.
