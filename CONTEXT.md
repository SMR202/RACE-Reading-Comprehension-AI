# RACE Reading Comprehension Project — Complete AI Agent Context
## Intelligent Reading Comprehension and Quiz Generation System
### FAST-NUCES | BS CS Spring 2026 | Artificial Intelligence

---

> **HOW TO USE THIS DOCUMENT**
> You are an AI coding assistant helping a student complete the Model B + UI portion of a university AI project. The student's partner has already completed Model A. Read every section carefully before writing any code. Follow all rules, constraints, and grading criteria exactly. The student is working in VS Code locally and may also use Google Colab T4 GPU. Produce complete, runnable, well-commented code only.

---

## PART 0 — PROJECT ENVIRONMENT

### Development Setup
- **IDE:** VS Code (local machine)
- **GPU:** Google Colab T4 (for any heavy training if needed)
- **Python:** 3.8+
- **Package manager:** pip
- **Model persistence:** joblib

### VS Code Setup Commands
```bash
# Create project structure
mkdir race_rc_project && cd race_rc_project
python -m venv venv

# Windows activation
venv\Scripts\activate
# macOS/Linux activation
source venv/bin/activate

# Install all dependencies
pip install streamlit scikit-learn pandas numpy matplotlib plotly joblib gensim nltk scipy
```

### Full Project Folder Structure (use exactly this)
```
race_rc_project/
├── data/
│   ├── raw/
│   │   ├── train.csv
│   │   ├── test.csv
│   │   └── val.csv
│   └── processed/
│       ├── ohe_features_train.pkl
│       └── vocab.pkl
├── models/
│   ├── model_a/
│   │   └── traditional/
│   │       ├── lr_classifier.pkl
│   │       ├── svm_classifier.pkl
│   │       └── ohe_vectorizer.pkl        ← partner's files
│   └── model_b/
│       └── traditional/
│           ├── distractor_ranker.pkl
│           ├── hint_scorer.pkl
│           └── vocab_b.pkl
├── src/
│   ├── preprocessing.py
│   ├── model_a_train.py                  ← partner's file (DO NOT MODIFY)
│   ├── model_b_train.py                  ← YOU build this
│   ├── model_b_inference.py              ← YOU build this
│   ├── inference.py                      ← unified inference API
│   └── evaluate.py
├── ui/
│   ├── app.py                            ← main Streamlit entry point
│   └── components/
│       ├── quiz_view.py
│       ├── hint_panel.py
│       └── dashboard.py
├── notebooks/
│   ├── EDA.ipynb
│   └── experiments.ipynb
├── tests/
│   └── test_inference.py
├── requirements.txt
└── README.md
```

### requirements.txt (pin these versions)
```
streamlit>=1.28.0
scikit-learn>=1.3.0
pandas>=2.0.0
numpy>=1.24.0
plotly>=5.17.0
joblib>=1.3.0
gensim>=4.3.0
nltk>=3.8.0
scipy>=1.11.0
matplotlib>=3.7.0
```

---

## PART 1 — DATASET OVERVIEW

### RACE Dataset
- **Source:** Chinese middle & high school English exams (Lai et al., 2017)
- **Size:** ~28,000 passages, ~100,000 questions
- **Train rows:** ~87,866
- **Format:** CSV via Kaggle

### Column Schema
| Column | Type | Description |
|--------|------|-------------|
| `id` | String | Unique entry ID |
| `article` | String | Full reading passage |
| `question` | String | Multiple-choice question |
| `A` | String | Option A |
| `B` | String | Option B |
| `C` | String | Option C |
| `D` | String | Option D |
| `answer` | String | Correct label: A, B, C, or D |

### Loading the Dataset
```python
import pandas as pd

train_df = pd.read_csv('data/raw/train.csv')
test_df  = pd.read_csv('data/raw/test.csv')
val_df   = pd.read_csv('data/raw/val.csv')

print(train_df.shape)    # (~87866, 8)
print(train_df.columns)  # id, article, question, A, B, C, D, answer
print(train_df.head(2))
```

---

## PART 2 — WHAT YOUR PARTNER BUILT (Model A) — READ-ONLY

### Model A: Question & Answer Generator / Verifier
Your partner built Model A. **Do not modify any Model A files.** You only need to call it from the UI.

### What Model A Does
1. **Answer Verification:** Given (article + question + option), predicts if the option is correct (binary classification)
2. **Question Generation:** Template-based generation + ML ranker to pick the best question from a passage

### Model A Architecture (what your partner likely built)
- **Logistic Regression** on One-Hot Encoding of (article + question + option) — primary classifier
- **SVM** on OHE + cosine similarity features — secondary classifier
- **Naive Bayes** for question type classification
- **K-Means or Label Propagation** for unsupervised clustering
- **Soft-vote ensemble** of LR + SVM + NB

### How to Call Model A in Your UI
```python
import joblib

# Load partner's saved models
lr_clf    = joblib.load('models/model_a/traditional/lr_classifier.pkl')
svm_clf   = joblib.load('models/model_a/traditional/svm_classifier.pkl')
ohe_vec   = joblib.load('models/model_a/traditional/ohe_vectorizer.pkl')

def verify_answer(article, question, option_text):
    """
    Returns probability (0-1) that option_text is the correct answer.
    Use the same feature pipeline your partner used.
    """
    combined = f"{article} {article} {question} {option_text}"
    X = ohe_vec.transform([combined])
    prob = lr_clf.predict_proba(X)[0][1]
    return prob

def get_best_answer(article, question, options: dict):
    """
    options = {'A': '...', 'B': '...', 'C': '...', 'D': '...'}
    Returns (predicted_label, confidence_score)
    """
    best_label, best_score = None, -1
    for label, text in options.items():
        score = verify_answer(article, question, text)
        if score > best_score:
            best_score, best_label = score, label
    return best_label, best_score
```

> **IMPORTANT:** Ask your partner what exact filenames and vectorizer class he used. If he used `TfidfVectorizer` instead of `OneHotEncoder`, update the load path accordingly. The call signature above is the interface you code against.

---

## PART 3 — MODEL A EVALUATION & IMPROVEMENT SUGGESTIONS

### How to Evaluate Model A (run this on val set)
```python
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import pandas as pd, joblib, numpy as np

val_df  = pd.read_csv('data/raw/val.csv')
ohe_vec = joblib.load('models/model_a/traditional/ohe_vectorizer.pkl')
lr_clf  = joblib.load('models/model_a/traditional/lr_classifier.pkl')

def build_rows(df):
    rows, labels = [], []
    for _, r in df.iterrows():
        correct = r['answer']
        for opt in ['A','B','C','D']:
            combined = f"{r['article']} {r['article']} {r['question']} {r[opt]}"
            rows.append(combined)
            labels.append(1 if opt == correct else 0)
    return rows, labels

texts, y_true = build_rows(val_df)
X_val = ohe_vec.transform(texts)
y_pred = lr_clf.predict(X_val)

print("Accuracy:", accuracy_score(y_true, y_pred))
print("Macro F1:", f1_score(y_true, y_pred, average='macro'))
print(classification_report(y_true, y_pred))
print(confusion_matrix(y_true, y_pred))
```

### Permitted Improvements to Model A (within classical ML rules)

> **RULE:** No neural networks, no BERT, no transformers. Only classical ML.

#### Improvement 1 — Better Feature Engineering (HIGH IMPACT)
```python
# Add handcrafted lexical features on top of OHE
import numpy as np
from scipy.sparse import hstack, csr_matrix

def jaccard_similarity(text1, text2):
    set1 = set(text1.lower().split())
    set2 = set(text2.lower().split())
    if not set1 or not set2:
        return 0.0
    return len(set1 & set2) / len(set1 | set2)

def build_extra_features(df):
    features = []
    for _, r in df.iterrows():
        correct = r['answer']
        art_words = set(r['article'].lower().split())
        q_words   = set(r['question'].lower().split())
        for opt in ['A','B','C','D']:
            opt_words = set(r[opt].lower().split())
            f = [
                jaccard_similarity(r['article'], r[opt]),   # article-option overlap
                jaccard_similarity(r['question'], r[opt]),  # question-option overlap
                len(r[opt].split()),                         # option length
                len(opt_words & art_words),                  # exact word matches
                len(opt_words & q_words),                    # question word matches
                len(r['article'].split()),                   # article length
                len(r['question'].split()),                  # question length
            ]
            features.append(f)
    return csr_matrix(np.array(features))

# Combine OHE features + handcrafted features
X_ohe   = ohe_vec.transform(texts)
X_extra = build_extra_features(val_df)
X_combined = hstack([X_ohe, X_extra])
```

#### Improvement 2 — Calibrated Probability Outputs
```python
from sklearn.calibration import CalibratedClassifierCV
# Wrap SVM (which has no native predict_proba) with calibration
calibrated_svm = CalibratedClassifierCV(svm_clf, method='sigmoid', cv='prefit')
calibrated_svm.fit(X_val, y_true)  # small calibration set
joblib.dump(calibrated_svm, 'models/model_a/traditional/calibrated_svm.pkl')
```

#### Improvement 3 — Better Ensemble (Stacking)
```python
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB

# Stack LR + SVM + NB with a meta-LR
estimators = [
    ('lr',  LogisticRegression(max_iter=1000, C=1.0)),
    ('nb',  MultinomialNB(alpha=0.1)),
]
stack = StackingClassifier(
    estimators=estimators,
    final_estimator=LogisticRegression(max_iter=500),
    cv=3,
    n_jobs=-1
)
stack.fit(X_train, y_train)
joblib.dump(stack, 'models/model_a/traditional/stacking_ensemble.pkl')
```

#### Improvement 4 — Sublinear TF weighting in OHE (bonus trick)
If your partner used `CountVectorizer`, switching to `TfidfVectorizer(sublinear_tf=True)` as the vectorizer while keeping all classifiers the same typically improves Macro F1 by 2–5 points on RACE with no other changes.

```python
from sklearn.feature_extraction.text import TfidfVectorizer
tfidf_vec = TfidfVectorizer(
    max_features=15000,
    stop_words='english',
    sublinear_tf=True,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95
)
X_train_tfidf = tfidf_vec.fit_transform(train_texts)
# retrain LR on this → compare F1 with partner's OHE baseline
```

---

## PART 4 — MODEL B: DISTRACTOR GENERATOR

### 4.1 Problem Definition
Given: `(article, question, correct_answer_text)`
Produce: 3 plausible but definitively wrong answer options

### 4.2 What Makes a Good Distractor
- **Plausible:** looks like a real answer to an uninformed reader
- **Incorrect:** definitively wrong relative to the passage
- **Diverse:** the 3 distractors are not trivially similar to each other
- **Grammatically consistent:** same syntactic form as the correct answer

### 4.3 Complete Distractor Pipeline — Step by Step

#### Step 1: Preprocessing Utilities
```python
# src/preprocessing.py

import re
import string
import pandas as pd
import numpy as np
from collections import Counter

STOPWORDS = set([
    'the','a','an','is','are','was','were','be','been','being',
    'have','has','had','do','does','did','will','would','could',
    'should','may','might','shall','can','need','dare','ought',
    'used','to','of','in','on','at','by','for','with','about',
    'against','between','into','through','during','before','after',
    'above','below','from','up','down','out','off','over','under',
    'again','further','then','once','and','but','or','nor','so',
    'yet','both','either','neither','not','only','own','same',
    'than','too','very','just','because','as','until','while',
    'i','me','my','myself','we','our','ours','ourselves','you',
    'your','yours','he','him','his','she','her','hers','it','its',
    'they','them','their','theirs','this','that','these','those',
    'what','which','who','whom','when','where','why','how','all',
    'each','every','few','more','most','other','some','such','no',
    'any','here','there'
])

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def tokenize(text: str) -> list:
    return clean_text(text).split()

def remove_stopwords(tokens: list) -> list:
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]

def get_content_words(text: str) -> list:
    return remove_stopwords(tokenize(text))

def split_into_sentences(text: str) -> list:
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if len(s.strip()) > 10]

def extract_candidate_phrases(article: str, min_len=2, max_len=6) -> list:
    """
    Extract noun-phrase-like n-grams from article as distractor candidates.
    Uses frequency-based heuristic (no NLP library required).
    """
    tokens = tokenize(article)
    candidates = set()
    # Unigrams (content words)
    for t in tokens:
        if t not in STOPWORDS and len(t) > 3:
            candidates.add(t)
    # Bigrams
    for i in range(len(tokens) - 1):
        if tokens[i] not in STOPWORDS or tokens[i+1] not in STOPWORDS:
            bigram = f"{tokens[i]} {tokens[i+1]}"
            candidates.add(bigram)
    # Trigrams
    for i in range(len(tokens) - 2):
        phrase = f"{tokens[i]} {tokens[i+1]} {tokens[i+2]}"
        candidates.add(phrase)
    return list(candidates)
```

#### Step 2: One-Hot Encoding Feature Builder for Model B
```python
# src/model_b_train.py  — Feature engineering section

import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer
from scipy.sparse import csr_matrix
from collections import Counter

def build_vocabulary(corpus: list, max_vocab=5000) -> dict:
    """Build word->index vocabulary from corpus."""
    counter = Counter()
    for text in corpus:
        counter.update(tokenize(text))
    # Keep top max_vocab words, excluding stopwords
    vocab_words = [w for w, _ in counter.most_common(max_vocab * 2)
                   if w not in STOPWORDS][:max_vocab]
    return {w: i for i, w in enumerate(vocab_words)}

def ohe_encode(text: str, vocab: dict) -> np.ndarray:
    """Encode text as a binary one-hot vector over vocabulary."""
    vec = np.zeros(len(vocab), dtype=np.float32)
    for token in tokenize(text):
        if token in vocab:
            vec[vocab[token]] = 1.0
    return vec

def cosine_similarity_vectors(v1: np.ndarray, v2: np.ndarray) -> float:
    """Cosine similarity between two dense vectors."""
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(np.dot(v1, v2) / (norm1 * norm2))

def build_candidate_features(candidate: str, correct_answer: str,
                              article: str, question: str,
                              vocab: dict) -> np.ndarray:
    """
    Build feature vector for a single distractor candidate.
    Features:
      [0] cosine similarity (OHE) of candidate vs correct answer
      [1] cosine similarity (OHE) of candidate vs article
      [2] cosine similarity (OHE) of candidate vs question
      [3] character-level Jaccard overlap with correct answer
      [4] word-level Jaccard overlap with correct answer
      [5] candidate frequency in article (normalized)
      [6] candidate length (word count, normalized)
      [7] exact substring match with correct answer (binary)
      [8] IS the candidate a substring of the correct answer (binary)
    """
    cand_vec    = ohe_encode(candidate, vocab)
    ans_vec     = ohe_encode(correct_answer, vocab)
    art_vec     = ohe_encode(article[:500], vocab)   # truncate for speed
    q_vec       = ohe_encode(question, vocab)

    cand_tokens = set(tokenize(candidate))
    ans_tokens  = set(tokenize(correct_answer))
    art_tokens  = tokenize(article)
    art_counter = Counter(art_tokens)

    # Jaccard
    def jaccard(s1, s2):
        if not s1 or not s2:
            return 0.0
        return len(s1 & s2) / len(s1 | s2)

    char_jacc = jaccard(set(candidate), set(correct_answer))
    word_jacc = jaccard(cand_tokens, ans_tokens)

    freq = sum(art_counter[w] for w in tokenize(candidate)) / max(len(art_tokens), 1)
    length_norm = min(len(candidate.split()) / 10.0, 1.0)
    exact_match = float(candidate.lower() == correct_answer.lower())
    is_substring = float(candidate.lower() in correct_answer.lower())

    features = np.array([
        cosine_similarity_vectors(cand_vec, ans_vec),
        cosine_similarity_vectors(cand_vec, art_vec),
        cosine_similarity_vectors(cand_vec, q_vec),
        char_jacc,
        word_jacc,
        freq,
        length_norm,
        exact_match,
        is_substring
    ], dtype=np.float32)

    return features
```

#### Step 3: Build Training Data for Distractor Ranker
```python
def build_distractor_training_data(df: pd.DataFrame, vocab: dict,
                                    n_rows: int = 5000):
    """
    Label = 1 if candidate is a WRONG option from RACE (plausible distractor)
    Label = 0 if candidate is a random low-frequency phrase (bad distractor)
    This gives the ranker signal on what a good distractor looks like.
    """
    X, y = [], []
    sample = df.sample(min(n_rows, len(df)), random_state=42)

    for _, row in sample.iterrows():
        article  = row['article']
        question = row['question']
        correct  = row[row['answer']]       # correct answer text
        options  = {k: row[k] for k in ['A','B','C','D']}

        # Positive examples: the actual RACE wrong options (good distractors)
        for k, text in options.items():
            if k != row['answer']:
                feats = build_candidate_features(text, correct, article, question, vocab)
                X.append(feats)
                y.append(1)   # good distractor

        # Negative examples: random phrases extracted from article
        candidates = extract_candidate_phrases(article)
        import random; random.shuffle(candidates)
        for cand in candidates[:3]:
            if cand.lower() not in correct.lower():
                feats = build_candidate_features(cand, correct, article, question, vocab)
                X.append(feats)
                y.append(0)   # bad distractor

    return np.array(X), np.array(y)
```

#### Step 4: Train the Distractor Ranker
```python
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report
import joblib, pandas as pd

def train_distractor_ranker():
    print("Loading data...")
    train_df = pd.read_csv('data/raw/train.csv')

    print("Building vocabulary...")
    corpus = train_df['article'].tolist()
    vocab  = build_vocabulary(corpus, max_vocab=5000)

    print("Building training features...")
    X, y = build_distractor_training_data(train_df, vocab, n_rows=8000)
    print(f"Training set: {X.shape}, class balance: {y.mean():.3f}")

    # Train Logistic Regression ranker
    lr = LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced')
    lr.fit(X, y)
    print("LR CV score:", cross_val_score(lr, X, y, cv=3, scoring='f1').mean())

    # Train Random Forest ranker (usually better)
    rf = RandomForestClassifier(n_estimators=100, class_weight='balanced',
                                 n_jobs=-1, random_state=42)
    rf.fit(X, y)
    print("RF CV score:", cross_val_score(rf, X, y, cv=3, scoring='f1').mean())

    # Save best model + vocab
    joblib.dump(rf,    'models/model_b/traditional/distractor_ranker.pkl')
    joblib.dump(vocab, 'models/model_b/traditional/vocab_b.pkl')
    print("Saved distractor ranker.")

if __name__ == '__main__':
    train_distractor_ranker()
```

#### Step 5: Inference — Generate Distractors
```python
# src/model_b_inference.py

import joblib, numpy as np, random
from src.preprocessing import (extract_candidate_phrases, build_candidate_features,
                                 tokenize, STOPWORDS)

def load_model_b():
    ranker = joblib.load('models/model_b/traditional/distractor_ranker.pkl')
    vocab  = joblib.load('models/model_b/traditional/vocab_b.pkl')
    return ranker, vocab

def get_distractors(article: str, question: str, correct_answer: str,
                    ranker, vocab, n=3) -> list:
    """
    Returns top-n distractor strings for the given (article, question, correct_answer).
    Applies a diversity penalty to avoid near-duplicate distractors.
    """
    candidates = extract_candidate_phrases(article)

    # Remove candidates that are the correct answer or substrings of it
    filtered = []
    ca_lower = correct_answer.lower()
    for cand in candidates:
        cl = cand.lower()
        if cl == ca_lower:
            continue
        if cl in ca_lower or ca_lower in cl:
            continue
        if len(cand.split()) < 1:
            continue
        filtered.append(cand)

    if not filtered:
        return ["Option not available"] * n

    # Build features for all candidates
    feat_matrix = np.array([
        build_candidate_features(c, correct_answer, article, question, vocab)
        for c in filtered
    ])

    # Score with ranker
    scores = ranker.predict_proba(feat_matrix)[:, 1]  # prob of being good distractor

    # Sort by score descending
    ranked = sorted(zip(filtered, scores), key=lambda x: x[1], reverse=True)

    # Apply diversity penalty: skip candidates too similar to already-selected ones
    selected = []
    selected_token_sets = []

    for cand, score in ranked:
        if len(selected) >= n:
            break
        cand_tokens = set(tokenize(cand))
        too_similar = False
        for sel_tokens in selected_token_sets:
            union = sel_tokens | cand_tokens
            inter = sel_tokens & cand_tokens
            overlap = len(inter) / len(union) if union else 0
            if overlap > 0.6:
                too_similar = True
                break
        if not too_similar:
            selected.append(cand)
            selected_token_sets.append(cand_tokens)

    # Pad if needed
    while len(selected) < n:
        selected.append(f"None of the above (option {len(selected)+1})")

    return selected[:n]
```

---

## PART 5 — MODEL B: HINT GENERATOR

### 5.1 Problem Definition
Given: `(article, question, correct_answer)`
Produce: 3 graduated hints (Hint 1 = vague, Hint 2 = more specific, Hint 3 = near-explicit)

### 5.2 Hint Scoring Strategy
Score each sentence in the article by its relevance to the question. The top-ranked sentences become hints (in order from least to most explicit).

### 5.3 Complete Hint Pipeline

#### Feature Engineering for Hint Scorer
```python
def build_hint_sentence_features(sentence: str, question: str,
                                   article: str, vocab: dict,
                                   sentence_index: int,
                                   total_sentences: int) -> np.ndarray:
    """
    Features for scoring a sentence as a hint:
      [0]  keyword overlap (Jaccard) with question
      [1]  cosine similarity (OHE) with question
      [2]  cosine similarity (OHE) with article (as global context)
      [3]  sentence position (normalized: 0=start, 1=end)
      [4]  sentence length (normalized)
      [5]  number of question words found in sentence (normalized)
      [6]  TF of question content words in sentence
    """
    from src.preprocessing import (ohe_encode, cosine_similarity_vectors,
                                    tokenize, STOPWORDS, get_content_words)

    sent_vec = ohe_encode(sentence, vocab)
    q_vec    = ohe_encode(question, vocab)
    art_vec  = ohe_encode(article[:500], vocab)

    sent_tokens = set(tokenize(sentence))
    q_tokens    = set(get_content_words(question))

    # Jaccard with question content words
    def jaccard(s1, s2):
        if not s1 or not s2:
            return 0.0
        return len(s1 & s2) / len(s1 | s2)

    kw_overlap = jaccard(sent_tokens, q_tokens)
    cos_q      = cosine_similarity_vectors(sent_vec, q_vec)
    cos_art    = cosine_similarity_vectors(sent_vec, art_vec)
    position   = sentence_index / max(total_sentences - 1, 1)
    length     = min(len(sentence.split()) / 30.0, 1.0)

    # Count question content words found in sentence
    q_words_found = sum(1 for w in q_tokens if w in sent_tokens)
    q_coverage    = q_words_found / max(len(q_tokens), 1)

    # TF of question words in sentence
    sent_word_list = tokenize(sentence)
    tf_q = sum(1 for w in sent_word_list if w in q_tokens) / max(len(sent_word_list), 1)

    return np.array([
        kw_overlap, cos_q, cos_art, position, length, q_coverage, tf_q
    ], dtype=np.float32)
```

#### Train the Hint Scorer
```python
def build_hint_training_data(df: pd.DataFrame, vocab: dict, n_rows: int = 3000):
    """
    Label = 1 if sentence contains the correct answer text (gold hint sentence)
    Label = 0 otherwise
    """
    from src.preprocessing import split_into_sentences
    X, y = [], []
    sample = df.sample(min(n_rows, len(df)), random_state=42)

    for _, row in sample.iterrows():
        article  = row['article']
        question = row['question']
        correct  = row[row['answer']]
        sentences = split_into_sentences(article)

        for i, sent in enumerate(sentences):
            feats = build_hint_sentence_features(
                sent, question, article, vocab, i, len(sentences)
            )
            # Gold: sentence contains a significant portion of the correct answer
            ans_tokens  = set(tokenize(correct))
            sent_tokens = set(tokenize(sent))
            overlap = len(ans_tokens & sent_tokens) / max(len(ans_tokens), 1)
            label = 1 if overlap > 0.4 else 0
            X.append(feats)
            y.append(label)

    return np.array(X), np.array(y)

def train_hint_scorer():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report
    import pandas as pd, joblib

    train_df = pd.read_csv('data/raw/train.csv')
    vocab    = joblib.load('models/model_b/traditional/vocab_b.pkl')

    print("Building hint training data...")
    X, y = build_hint_training_data(train_df, vocab, n_rows=4000)
    print(f"Hint dataset: {X.shape}, positive rate: {y.mean():.3f}")

    scorer = LogisticRegression(max_iter=1000, class_weight='balanced', C=0.5)
    scorer.fit(X, y)

    joblib.dump(scorer, 'models/model_b/traditional/hint_scorer.pkl')
    print("Saved hint scorer.")
```

#### Hint Inference
```python
def get_hints(article: str, question: str, correct_answer: str,
              hint_scorer, vocab, n_hints: int = 3) -> list:
    """
    Returns 3 graduated hints.
    Hint 1 = weakest (least specific to correct answer)
    Hint 3 = strongest (near-explicit)
    """
    from src.preprocessing import split_into_sentences

    sentences = split_into_sentences(article)
    if not sentences:
        return ["Read the article carefully."] * n_hints

    # Score all sentences
    features = np.array([
        build_hint_sentence_features(s, question, article, vocab, i, len(sentences))
        for i, s in enumerate(sentences)
    ])

    scores = hint_scorer.predict_proba(features)[:, 1]
    ranked = sorted(zip(sentences, scores), key=lambda x: x[1], reverse=True)

    # Select top candidates, ensuring they are not identical
    seen = set()
    selected = []
    for sent, score in ranked:
        normalized = ' '.join(sent.lower().split())
        if normalized not in seen:
            seen.add(normalized)
            selected.append(sent)
        if len(selected) >= n_hints * 2:
            break

    # Hint 3 = most relevant (near-explicit), Hint 1 = least relevant
    # Return in ASCENDING relevance order for graduated reveal
    hints = selected[:n_hints]
    hints.reverse()   # Hint 1 weakest → Hint 3 strongest

    while len(hints) < n_hints:
        hints.append("Consider re-reading the passage carefully.")

    return hints
```

---

## PART 6 — UNIFIED INFERENCE API

```python
# src/inference.py
"""
Unified inference API. Called by the Streamlit UI.
Never import from ui/ here.
"""

import joblib
import time
import pandas as pd
import numpy as np
from pathlib import Path

# ── Model B ──────────────────────────────────────────────────
from src.model_b_inference import load_model_b, get_distractors, get_hints
from src.preprocessing import split_into_sentences

_model_b_cache = {}

def _get_model_b():
    if 'ranker' not in _model_b_cache:
        ranker, vocab = load_model_b()
        hint_scorer   = joblib.load('models/model_b/traditional/hint_scorer.pkl')
        _model_b_cache['ranker']       = ranker
        _model_b_cache['vocab']        = vocab
        _model_b_cache['hint_scorer']  = hint_scorer
    return (_model_b_cache['ranker'],
            _model_b_cache['vocab'],
            _model_b_cache['hint_scorer'])

# ── Model A ──────────────────────────────────────────────────
_model_a_cache = {}

def _get_model_a():
    if 'lr' not in _model_a_cache:
        _model_a_cache['lr']  = joblib.load('models/model_a/traditional/lr_classifier.pkl')
        _model_a_cache['vec'] = joblib.load('models/model_a/traditional/ohe_vectorizer.pkl')
    return _model_a_cache['lr'], _model_a_cache['vec']

# ── Public API ────────────────────────────────────────────────

def run_full_inference(article: str, question: str,
                       correct_answer: str, options: dict) -> dict:
    """
    Complete inference pipeline for one RACE sample.

    Args:
        article:        passage text
        question:       question string
        correct_answer: text of the correct answer option
        options:        {'A': '...', 'B': '...', 'C': '...', 'D': '...'} (optional)

    Returns dict with keys:
        distractors, hints, model_b_latency_ms,
        model_a_prediction, model_a_confidence, model_a_latency_ms
    """
    result = {}

    # — Model B: Distractors —
    t0 = time.time()
    ranker, vocab, hint_scorer = _get_model_b()
    distractors = get_distractors(article, question, correct_answer, ranker, vocab)
    hints       = get_hints(article, question, correct_answer, hint_scorer, vocab)
    result['distractors']         = distractors
    result['hints']               = hints
    result['model_b_latency_ms']  = round((time.time() - t0) * 1000, 1)

    # — Model A: Verification (if options provided) —
    if options:
        t1 = time.time()
        try:
            lr, vec = _get_model_a()
            best_label, best_score = None, -1
            for label, text in options.items():
                combined = f"{article} {article} {question} {text}"
                X = vec.transform([combined])
                prob = lr.predict_proba(X)[0][1]
                if prob > best_score:
                    best_score, best_label = prob, label
            result['model_a_prediction']  = best_label
            result['model_a_confidence']  = round(best_score, 4)
        except Exception as e:
            result['model_a_prediction']  = 'N/A'
            result['model_a_confidence']  = 0.0
        result['model_a_latency_ms'] = round((time.time() - t1) * 1000, 1)
    else:
        result['model_a_prediction']  = None
        result['model_a_confidence']  = None
        result['model_a_latency_ms']  = 0

    return result
```

---

## PART 7 — STREAMLIT UI (ALL 4 SCREENS)

### 7.1 Architecture Plan
The UI is a single multi-page Streamlit app using `st.session_state` to maintain state across screens. Use tabs for the 4 required views.

### 7.2 Complete app.py
```python
# ui/app.py

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import time
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.inference import run_full_inference

# ── Page Config (MUST be first st. call) ─────────────────────
st.set_page_config(
    page_title  = "RACE Reading Comprehension AI",
    page_icon   = "📚",
    layout      = "wide",
    initial_sidebar_state = "expanded"
)

# ── Session State Initialization ─────────────────────────────
def init_state():
    defaults = {
        'article'         : '',
        'question'        : '',
        'correct_answer'  : '',
        'options'         : {},
        'distractors'     : [],
        'hints'           : [],
        'hints_used'      : 0,
        'answer_revealed' : False,
        'user_answer'     : None,
        'check_result'    : None,
        'inference_done'  : False,
        'model_a_pred'    : None,
        'model_a_conf'    : None,
        'session_log'     : [],   # list of dicts for analytics
        'model_b_latency' : [],
        'model_a_latency' : [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.title("📚 RACE AI System")
    st.markdown("---")
    st.markdown("**Navigation**")
    st.markdown("""
    - 📄 **Article Input** — paste or load passage
    - ❓ **Quiz View** — answer the question
    - 💡 **Hints** — graduated hints
    - 📊 **Analytics** — model performance
    """)
    st.markdown("---")
    st.caption("FAST-NUCES | AI Project 2026")
    st.caption("Model B + UI by: [Your Name]")
    st.caption("Model A by: [Partner Name]")

# ── Main Tabs ─────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📄 Article Input",
    "❓ Quiz View",
    "💡 Hints",
    "📊 Analytics"
])

# ════════════════════════════════════════════════════════════
# SCREEN 1 — ARTICLE INPUT
# ════════════════════════════════════════════════════════════
with tab1:
    st.header("📄 Article Input")
    st.markdown("Paste a reading passage below, or load a random sample from RACE.")

    col_load, col_clear = st.columns([1, 1])

    with col_load:
        if st.button("🎲 Load Random RACE Sample", use_container_width=True):
            try:
                df = pd.read_csv('data/raw/test.csv')
                sample = df.sample(1, random_state=int(time.time()) % 1000).iloc[0]
                st.session_state.article        = sample['article']
                st.session_state.question       = sample['question']
                correct_key                     = sample['answer']
                st.session_state.correct_answer = sample[correct_key]
                st.session_state.options        = {
                    k: sample[k] for k in ['A', 'B', 'C', 'D']
                }
                st.session_state.inference_done  = False
                st.session_state.hints_used      = 0
                st.session_state.answer_revealed = False
                st.session_state.user_answer     = None
                st.session_state.check_result    = None
                st.success("Loaded a random RACE sample!")
            except Exception as e:
                st.error(f"Could not load dataset: {e}")

    with col_clear:
        if st.button("🗑️ Clear All", use_container_width=True):
            for key in ['article','question','correct_answer','options',
                        'inference_done','distractors','hints','hints_used',
                        'answer_revealed','user_answer','check_result']:
                st.session_state[key] = '' if isinstance(st.session_state[key], str) else \
                                        [] if isinstance(st.session_state[key], list) else \
                                        {} if isinstance(st.session_state[key], dict) else \
                                        False if isinstance(st.session_state[key], bool) else None

    # Text inputs
    st.session_state.article = st.text_area(
        "Reading Passage",
        value=st.session_state.article,
        height=300,
        placeholder="Paste your reading passage here..."
    )

    st.session_state.question = st.text_input(
        "Question",
        value=st.session_state.question,
        placeholder="Enter the comprehension question..."
    )

    st.session_state.correct_answer = st.text_input(
        "Correct Answer (text)",
        value=st.session_state.correct_answer,
        placeholder="Enter the correct answer text..."
    )

    st.markdown("---")
    st.markdown("**Submit to run AI models:**")

    if st.button("🚀 Submit — Run AI Models", type="primary", use_container_width=True):
        if not st.session_state.article.strip():
            st.error("Please enter a reading passage.")
        elif not st.session_state.question.strip():
            st.error("Please enter a question.")
        elif not st.session_state.correct_answer.strip():
            st.error("Please enter the correct answer.")
        else:
            with st.spinner("Running AI models — please wait..."):
                t_start = time.time()
                try:
                    result = run_full_inference(
                        article        = st.session_state.article,
                        question       = st.session_state.question,
                        correct_answer = st.session_state.correct_answer,
                        options        = st.session_state.options or {}
                    )
                    st.session_state.distractors     = result['distractors']
                    st.session_state.hints           = result['hints']
                    st.session_state.model_a_pred    = result.get('model_a_prediction')
                    st.session_state.model_a_conf    = result.get('model_a_confidence')
                    st.session_state.inference_done  = True
                    st.session_state.hints_used      = 0
                    st.session_state.answer_revealed = False
                    st.session_state.user_answer     = None
                    st.session_state.check_result    = None

                    # Log to analytics
                    st.session_state.model_b_latency.append(result['model_b_latency_ms'])
                    st.session_state.model_a_latency.append(result.get('model_a_latency_ms', 0))

                    total_ms = round((time.time() - t_start) * 1000, 1)
                    st.success(f"✅ Done! Total inference time: {total_ms} ms. "
                               f"Switch to the **Quiz View** tab.")
                except Exception as e:
                    st.error(f"Inference error: {e}")
                    st.exception(e)

# ════════════════════════════════════════════════════════════
# SCREEN 2 — QUIZ VIEW
# ════════════════════════════════════════════════════════════
with tab2:
    st.header("❓ Quiz View")

    if not st.session_state.inference_done:
        st.info("Please go to **Article Input** and submit a passage first.")
    else:
        # Show article (truncated)
        with st.expander("📖 Reading Passage", expanded=False):
            st.write(st.session_state.article)

        st.subheader(st.session_state.question)
        st.markdown("---")

        # Build quiz options: 1 correct + 3 AI distractors
        correct = st.session_state.correct_answer
        distractors = st.session_state.distractors[:3]

        # Shuffle options
        import random
        all_options = [correct] + distractors
        random.seed(42)
        random.shuffle(all_options)
        option_labels = {chr(65+i): opt for i, opt in enumerate(all_options)}
        correct_label = [k for k, v in option_labels.items() if v == correct][0]

        st.markdown("**Select your answer:**")
        user_choice = st.radio(
            label     = "Options",
            options   = list(option_labels.keys()),
            format_func = lambda k: f"**{k}.** {option_labels[k]}",
            label_visibility = "collapsed"
        )

        if st.button("✅ Check Answer", type="primary"):
            st.session_state.user_answer   = user_choice
            st.session_state.check_result  = (user_choice == correct_label)

            # Log result
            st.session_state.session_log.append({
                'question'     : st.session_state.question[:60],
                'user_answer'  : user_choice,
                'correct'      : correct_label,
                'is_correct'   : user_choice == correct_label,
                'model_a_pred' : st.session_state.model_a_pred,
                'timestamp'    : time.strftime('%H:%M:%S')
            })

        # Show result
        if st.session_state.check_result is not None:
            if st.session_state.check_result:
                st.success("🎉 Correct! Well done.")
            else:
                st.error(f"❌ Incorrect. The correct answer was **{correct_label}: {correct}**")

            if st.session_state.model_a_pred:
                st.info(f"🤖 Model A predicted: **{st.session_state.model_a_pred}** "
                        f"(confidence: {st.session_state.model_a_conf:.1%})")

        st.markdown("---")
        st.caption("⚠️ These options include AI-generated distractors. "
                   "AI-generated answers may contain errors.")

# ════════════════════════════════════════════════════════════
# SCREEN 3 — HINT PANEL
# ════════════════════════════════════════════════════════════
with tab3:
    st.header("💡 Hint Panel")

    if not st.session_state.inference_done:
        st.info("Please go to **Article Input** and submit a passage first.")
    else:
        hints = st.session_state.hints
        hints_used = st.session_state.hints_used

        st.markdown(f"**Question:** {st.session_state.question}")
        st.markdown("---")

        hint_labels = ["🔵 Hint 1 (General)", "🟡 Hint 2 (More Specific)", "🔴 Hint 3 (Near-Explicit)"]

        for i in range(3):
            if i < hints_used:
                with st.expander(hint_labels[i], expanded=True):
                    st.write(hints[i] if i < len(hints) else "No more hints available.")
            else:
                st.expander(hint_labels[i], expanded=False)

        if hints_used < 3:
            if st.button(f"💡 Reveal {hint_labels[hints_used].split('(')[0].strip()}",
                         use_container_width=True):
                st.session_state.hints_used += 1
                st.rerun()
        else:
            st.warning("You have used all hints.")

        st.markdown("---")
        if hints_used >= 3 or st.session_state.answer_revealed:
            if st.button("👁️ Reveal Answer", type="primary", use_container_width=True):
                st.session_state.answer_revealed = True

        if st.session_state.answer_revealed:
            st.success(f"✅ The correct answer is: **{st.session_state.correct_answer}**")

# ════════════════════════════════════════════════════════════
# SCREEN 4 — ANALYTICS DASHBOARD
# ════════════════════════════════════════════════════════════
with tab4:
    st.header("📊 Analytics Dashboard")
    st.markdown("Model performance metrics for this session.")

    col1, col2, col3, col4 = st.columns(4)
    log = st.session_state.session_log
    n_attempts = len(log)
    n_correct  = sum(1 for r in log if r['is_correct'])
    accuracy   = n_correct / n_attempts if n_attempts > 0 else 0

    col1.metric("Total Attempts",    n_attempts)
    col2.metric("Correct Answers",   n_correct)
    col3.metric("User Accuracy",     f"{accuracy:.1%}")
    col4.metric("Questions Asked",   n_attempts)

    st.markdown("---")

    # Latency
    st.subheader("Inference Latency")
    lat_col1, lat_col2 = st.columns(2)
    b_lats = st.session_state.model_b_latency
    a_lats = st.session_state.model_a_latency

    with lat_col1:
        if b_lats:
            st.metric("Model B Avg Latency",
                      f"{np.mean(b_lats):.0f} ms",
                      f"last: {b_lats[-1]} ms")
        else:
            st.metric("Model B Avg Latency", "—")

    with lat_col2:
        if a_lats and any(x > 0 for x in a_lats):
            st.metric("Model A Avg Latency",
                      f"{np.mean([x for x in a_lats if x > 0]):.0f} ms",
                      f"last: {a_lats[-1]} ms")
        else:
            st.metric("Model A Avg Latency", "—")

    # Latency chart
    if b_lats:
        fig_lat = px.line(
            x=list(range(1, len(b_lats)+1)),
            y=b_lats,
            labels={'x': 'Request #', 'y': 'Latency (ms)'},
            title='Model B Inference Latency Over Session'
        )
        st.plotly_chart(fig_lat, use_container_width=True)

    st.markdown("---")
    st.subheader("Session Log")

    if log:
        log_df = pd.DataFrame(log)
        st.dataframe(log_df, use_container_width=True)

        # Download button
        csv = log_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label    = "⬇️ Export Session Log (CSV)",
            data     = csv,
            file_name = f"session_log_{time.strftime('%Y%m%d_%H%M%S')}.csv",
            mime     = "text/csv"
        )
    else:
        st.info("No quiz attempts recorded yet. Answer some questions to see analytics.")
```

### 7.3 Running the App
```bash
# From project root
streamlit run ui/app.py
# Opens at http://localhost:8501
```

---

## PART 8 — EVALUATION (src/evaluate.py)

```python
# src/evaluate.py

import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                              recall_score, confusion_matrix, classification_report)
from src.preprocessing import split_into_sentences, get_content_words
from src.model_b_inference import load_model_b, get_distractors, get_hints

def evaluate_model_b_distractor(test_df: pd.DataFrame, n_samples=200):
    """
    Evaluate distractor ranker:
    - Accuracy: top-1 distractor is NOT the correct answer (should always be true)
    - Precision: how many generated distractors appear in RACE's original wrong options
    - Recall: of the 3 original wrong options, how many did we recover
    """
    ranker, vocab, hint_scorer = load_all_model_b()

    precisions, recalls, f1s = [], [], []
    distractor_is_not_answer = 0

    sample = test_df.sample(min(n_samples, len(test_df)), random_state=42)

    for _, row in sample.iterrows():
        article  = row['article']
        question = row['question']
        correct  = row[row['answer']]
        gold_wrong = {row[k].lower().strip()
                      for k in ['A','B','C','D'] if k != row['answer']}

        distractors = get_distractors(article, question, correct, ranker, vocab)
        gen_set     = {d.lower().strip() for d in distractors}

        # Check none is the correct answer
        if correct.lower().strip() not in gen_set:
            distractor_is_not_answer += 1

        # Token-level overlap precision/recall
        tp = sum(1 for d in gen_set if any(
            len(set(d.split()) & set(g.split())) /
            max(len(set(d.split()) | set(g.split())), 1) > 0.3
            for g in gold_wrong
        ))
        precision = tp / max(len(gen_set), 1)
        recall    = tp / max(len(gold_wrong), 1)
        f1        = (2 * precision * recall / max(precision + recall, 1e-6))

        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    print("=== Model B — Distractor Evaluation ===")
    print(f"Accuracy (no correct answer leaked): {distractor_is_not_answer/n_samples:.3f}")
    print(f"Precision (token overlap):           {np.mean(precisions):.3f}")
    print(f"Recall    (token overlap):           {np.mean(recalls):.3f}")
    print(f"F1        (token overlap):           {np.mean(f1s):.3f}")
    return {
        'accuracy' : distractor_is_not_answer / n_samples,
        'precision': np.mean(precisions),
        'recall'   : np.mean(recalls),
        'f1'       : np.mean(f1s)
    }


def evaluate_model_b_hints(test_df: pd.DataFrame, n_samples=200):
    """
    Precision @ K: fraction of top-K hint sentences that
    share significant content with the gold answer sentence.
    """
    ranker, vocab, hint_scorer = load_all_model_b()
    precisions = []

    sample = test_df.sample(min(n_samples, len(test_df)), random_state=42)

    for _, row in sample.iterrows():
        article  = row['article']
        question = row['question']
        correct  = row[row['answer']]
        hints    = get_hints(article, question, correct, hint_scorer, vocab)

        ans_tokens = set(get_content_words(correct))
        hits = 0
        for hint in hints:
            hint_tokens = set(get_content_words(hint))
            overlap = len(ans_tokens & hint_tokens) / max(len(ans_tokens), 1)
            if overlap > 0.2:
                hits += 1
        precisions.append(hits / max(len(hints), 1))

    print("=== Model B — Hint Evaluation ===")
    print(f"Precision @ 3 (content overlap): {np.mean(precisions):.3f}")
    return {'precision_at_3': np.mean(precisions)}


def load_all_model_b():
    ranker      = joblib.load('models/model_b/traditional/distractor_ranker.pkl')
    vocab       = joblib.load('models/model_b/traditional/vocab_b.pkl')
    hint_scorer = joblib.load('models/model_b/traditional/hint_scorer.pkl')
    return ranker, vocab, hint_scorer


if __name__ == '__main__':
    test_df = pd.read_csv('data/raw/test.csv')
    evaluate_model_b_distractor(test_df, n_samples=200)
    evaluate_model_b_hints(test_df, n_samples=200)
```

---

## PART 9 — GRADING CHECKLIST

### Your marks (40–50 total)

| Component | Marks | What Earns Full Marks | Status |
|-----------|-------|----------------------|--------|
| Model B — Distractor Gen | 15 | RF ranker trained, diversity penalty applied, Precision/Recall/F1/Confusion Matrix reported | ☐ |
| Model B — Hint Gen | 10 | 3 graduated hints, LR scorer trained, Precision@K reported | ☐ |
| UI | 15 | All 4 screens work, error handling, loading spinner, CSV export, colour-coded results | ☐ |
| Final Report (shared) | ~3 | Your sections: Model B design, UI design, evaluation | ☐ |
| Code Quality (shared) | ~2 | Comments, clean structure, requirements.txt | ☐ |

### Bonus Opportunities

| Bonus | How |
|-------|-----|
| TF-IDF instead of OHE for distractor ranking | Swap `ohe_encode` for `TfidfVectorizer`, compare F1 |
| Word2Vec nearest-neighbour distractors | Load Google News Word2Vec via gensim, retrieve top-N nearest words not in passage |
| BLEU-1 score on distractors | `nltk.translate.bleu_score.sentence_bleu` vs original wrong options |
| Pairwise cosine diversity score | Report average pairwise distance between the 3 generated distractors |
| Human evaluation (5 samples, 1–5 Likert) | Include form + results in report |
| Model A improvement (stacking ensemble) | Permitted as bonus — compare F1 with partner's baseline |

---

## PART 10 — COMMON MISTAKES TO AVOID

| Mistake | Fix |
|---------|-----|
| Calling `fit_transform()` on test/val data | Only `fit()` on train; `transform()` on val/test |
| Forgetting to save vocab alongside the model | Always `joblib.dump(vocab, 'vocab_b.pkl')` |
| Dense matrix crash on large data | Keep sparse; only convert small arrays |
| Distractors identical to correct answer | Filter before scoring; check `.lower()` substring match |
| `st.set_page_config()` not first | It MUST be the very first Streamlit call |
| Not handling empty article/question input | Add `if not article.strip(): st.error(...)` |
| Model files not found on Colab | Copy models/ folder to Colab or use Google Drive mount |
| Hints all from same part of article | Enforce min sentence-index distance between selected hints |

---

## PART 11 — STEP-BY-STEP EXECUTION ORDER

Run these scripts in this exact order:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download NLTK data (if using NLTK anywhere)
python -c "import nltk; nltk.download('punkt')"

# 3. Build vocabulary and train distractor ranker
python src/model_b_train.py

# 4. Train hint scorer (add this function call at bottom of model_b_train.py)
# train_hint_scorer()

# 5. Evaluate Model B
python src/evaluate.py

# 6. Run Streamlit UI
streamlit run ui/app.py
```

---

## PART 12 — FINAL REPORT — YOUR SECTIONS

Write these sections for the final report PDF:

**Section 6 — Model B: Design, Training, Results**
- Distractor pipeline architecture diagram
- Feature table (9 features, what each captures)
- Training set size, class balance
- Results table: Accuracy, Precision, Recall, F1, Confusion Matrix
- Hint scorer architecture, Precision@3 result

**Section 7 — User Interface**
- Screenshot of each of the 4 screens
- Tech stack justification (Streamlit — easy, Python-native, no JS needed)
- UX decisions made

**Section 8 — Evaluation & Discussion (your parts)**
- Compare RF distractor ranker vs LR ranker
- Latency measurements
- Human evaluation table (5 samples rated 1–5)

**Section 9 — Limitations**
- OHE loses word order → distractors may be grammatically inconsistent
- No semantic understanding → "pupil" and "student" treated differently
- Hint quality depends on passage structure

---

## PART 13 — REFERENCES (cite these in your report)

1. Lai, G. et al. (2017). RACE: Large-scale ReAding Comprehension Dataset From Examinations. EMNLP 2017.
2. Guo, Q. et al. (2016). Generating Distractors for Reading Comprehension Questions from Real Examinations. AAAI 2016.
3. Jiang, Y. & Lee, H.-Y. (2017). What Click-Through Data Can Tell Us About Distractor Quality. BEA Workshop.
4. Du, X. et al. (2017). Learning to Ask: Neural Question Generation for Reading Comprehension. ACL 2017.
5. Papineni, K. et al. (2002). BLEU: a Method for Automatic Evaluation of Machine Translation. ACL 2002.

---

*End of context document. Generated for FAST-NUCES AI Project Spring 2026.*
*Student scope: Model B (Distractor + Hint) + Full Streamlit UI + Model A evaluation.*