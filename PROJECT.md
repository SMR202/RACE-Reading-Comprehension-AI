# Intelligent Reading Comprehension and Quiz Generation System
### Artificial Intelligence — BS (CS) Spring 2026 | NUCES FAST Islamabad

---

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [The RACE Dataset](#2-the-race-dataset)
3. [Project Objectives & Learning Outcomes](#3-project-objectives--learning-outcomes)
4. [System Architecture](#4-system-architecture)
5. [Model A — Question & Answer Generator / Verifier](#5-model-a--question--answer-generator--verifier)
6. [Model B — Distractor & Hint Generator](#6-model-b--distractor--hint-generator)
7. [TF-IDF Reference](#7-tf-idf-reference)
8. [Streamlit UI Guide](#8-streamlit-ui-guide)
9. [User Interface Design Requirements](#9-user-interface-design-requirements)
10. [Recommended Technical Stack](#10-recommended-technical-stack)
11. [Project Folder Structure](#11-project-folder-structure)
12. [Implementation Plan & Milestones](#12-implementation-plan--milestones)
13. [Grading Rubric](#13-grading-rubric)
14. [Constraints & Ethical Considerations](#14-constraints--ethical-considerations)
15. [Deliverables Summary](#15-deliverables-summary)
16. [Final Report Structure](#16-final-report-structure)
17. [Suggested References](#17-suggested-references)

---

## 1. Project Overview

This project challenges students to design and implement an **Intelligent Reading Comprehension (RC) System** built on the RACE dataset — one of the largest and most challenging English reading comprehension benchmarks available. The system integrates two distinct AI pipelines and exposes them through an interactive user interface.

### What You Will Build

| Component | Description |
|-----------|-------------|
| **Model A** | Question & Answer Generator / Verifier — Traditional ML models |
| **Model B** | Distractor & Hint Generator — Traditional ML models |
| **UI Layer** | A polished multi-screen application (Streamlit / PyQt5 / React etc.) wiring both models together |

The system automatically:
- Generates comprehension questions
- Predicts correct answers
- Creates distractor options
- Evaluates user responses
- Provides hints

---

## 2. The RACE Dataset

**RACE** (ReAding Comprehension from Examinations) was originally published by Lai et al. (2017). It is composed of English reading passages and multiple-choice questions extracted from real Chinese middle-school and high-school English examinations (age range 12–18).

### Dataset Statistics

| Metric | Value |
|--------|-------|
| Total Passages | 28,000+ |
| Total Questions | ~100,000 |
| Question Types | Multiple-choice (A / B / C / D) |
| Source | Chinese middle & high school English exams |
| Language | English |
| Loading Method | pandas.read_csv() |
| Split | Train / Dev / Test |

- Expected training rows: ~87,866
- The proportion of reasoning-heavy questions is **larger** in RACE than in other RC benchmarks.

### Dataset Column Schema

| Column | Type | Description |
|--------|------|-------------|
| `id` | String | Unique identifier for the entry |
| `article` | String | Full reading passage (paragraph-level text) |
| `question` | String | Multiple-choice question related to the article |
| `A` | String | Answer option A |
| `B` | String | Answer option B |
| `C` | String | Answer option C |
| `D` | String | Answer option D |
| `answer` | String | Correct answer label (A, B, C, or D) |

---

## 3. Project Objectives & Learning Outcomes

By the end of this project, students will be able to:

1. Understand and preprocess a large-scale ML dataset (RACE).
2. Design and train classical ML models for text generation and classification tasks.
3. Implement Traditional ML baselines (Logistic Regression, Naive Bayes, SVM, One-Hot Encoding, etc.) and compare them.
   - **Note:** TF-IDF vectorization is **optional**; students are encouraged to use **One-Hot Encoding** as the primary classical ML feature representation technique.
4. Build a functional AI pipeline integrating two specialized ML models.
5. Develop a user-facing application with a clear, smooth interface.
6. Document model performance using standard ML evaluation metrics.
7. Produce clean, reproducible code and a final project report.

### Learning Outcomes at a Glance

| Area | Skills |
|------|--------|
| **ML Engineering** | Feature engineering, model selection, ensembles, hyperparameter tuning |
| **Software Design** | Modular architecture, API design, UI/UX principles |
| **Evaluation** | Accuracy, F1, Exact Match, RMSE, MAE, MSE, R² Score, Confusion Matrix, etc. |

---

## 4. System Architecture

### 4.1 High-Level Architecture

The system is divided into **three independently deployable layers** that communicate through well-defined interfaces:

| Layer | Responsibility |
|-------|----------------|
| **Data Layer** | RACE dataset loading, preprocessing, feature engineering, train/val/test split management |
| **Model Layer** | Model A (Q&A Gen/Verifier) and Model B (Distractor/Hint Gen) training, inference, and persistence |
| **UI Layer** | User and developer-facing interface: input handling, result display, feedback loop |

### 4.2 Data Flow

```
[RACE Dataset (CSV/Parquet)]
         |
         v
[Preprocessing Module]
 • Lowercasing & punctuation removal
 • One-Hot Encoding (primary feature representation)
 • TF-IDF vectorization (scikit-learn) [Optional]
 • Cosine similarity matrix
 • Handcrafted lexical features
         |
   +-----+-----+
   |           |
   v           v
[Model A]   [Model B]
Answer      Distractor
Verifier    Ranker +
+ Template  Hint Extractor
Generator
   |           |
   +-----+-----+
         |
         v
[UI — Streamlit / PyQt5 / React]
```

---

## 5. Model A — Question & Answer Generator / Verifier

### 5.1 Problem Definition

Model A takes a reading passage as input and performs **two tasks**:

- **Generation task:** Produce a meaningful multiple-choice question and identify the correct answer from the passage.
- **Verification task:** Given an article, a question, and a chosen option, predict whether the selected option is correct.

### 5.2 Supervised Learning Models for Answer Verification

| Architecture | Best For | Complexity | Suggested Library |
|---|---|---|---|
| Logistic Regression | Answer verification | Medium | scikit-learn |
| Support Vector Machine (SVM) | Answer verification & ranking | Low | scikit-learn |
| Naive Bayes | Question type classification | Medium | scikit-learn |
| Random Forest / XGBoost | Difficulty estimation & ensemble | Low–Medium | scikit-learn |

### 5.3 Unsupervised & Semi-Supervised Approaches

Students must explore **at least one** unsupervised or semi-supervised technique:

- **K-Means Clustering:** Group question-answer pairs by One-Hot Encoded feature similarity to discover latent answer patterns without labels. (TF-IDF feature similarity may also be used as an optional alternative.)
- **Label Propagation (Semi-Supervised):** Use a small labeled set to propagate labels to nearby unlabeled samples in feature space.
- **Gaussian Mixture Models (GMM):** Probabilistic clustering that assigns soft membership to question-answer clusters, useful for identifying question type patterns.
- **Evaluation:** Compare clustering purity, silhouette score, and semi-supervised F1 against fully supervised baselines.

> Note: Fine-tuning `bert-base-uncased` on RACE train split for 3–5 epochs is mentioned as a training reference point in the documentation.

### 5.4 Template-Based Question Generation with ML Ranking

For the generation sub-task, apply rule-based templates combined with a trained ML ranker:

- **Step 1:** Extract candidate sentences from the passage using One-Hot Encoded keyword overlap with the correct answer. (TF-IDF keyword overlap may optionally be used.)
- **Step 2:** Apply Wh-word templates (Who / What / Where / When / Why) to transform candidate sentences into questions.
- **Step 3:** Rank generated questions using a trained SVM or Random Forest classifier scoring fluency and relevance features.

### 5.5 Traditional ML Component

Students must implement **at least two** of the following:

| Model | Features Used | Task |
|-------|--------------|------|
| Logistic Regression | One-Hot Encoding of (article + question + option) [TF-IDF: optional] | Answer verification |
| Support Vector Machine | One-Hot Encoding + cosine similarity features [TF-IDF: optional] | Answer verification |
| Naive Bayes | Bag-of-words of question tokens | Question type classification |
| Random Forest | Handcrafted lexical features | Difficulty estimation |
| XGBoost | Semantic similarity + length features | Answer verification |

### 5.6 Ensemble Strategy

Students are encouraged to explore ensembling. Suggested strategies:

- **Soft voting:** Average probability outputs from multiple classifiers (e.g., SVM, Logistic Regression, Naive Bayes).
- **Hard voting:** Majority vote across N models.
- **Stacking:** Train a meta-classifier on the outputs of base models.

### 5.7 Evaluation Metrics for Model A

| Metric | Application |
|--------|-------------|
| Accuracy | Verification sub-task — fraction of correctly labeled options |
| Macro F1 | Verification sub-task — handles class imbalance |
| Exact Match (EM) | Verification — strict character-level match to gold label |

---

## 6. Model B — Distractor & Hint Generator

### 6.1 Problem Definition

Model B takes a reading passage, a question, and the correct answer as input and produces:

- **Three plausible distractors** (wrong answer options) that are semantically related but factually wrong.
- **One or more graduated hints** that guide the reader toward the correct answer without giving it away directly.

### 6.2 Why Distractor Generation is Challenging

Good distractors must satisfy several competing constraints simultaneously:

- **Plausibility:** They must look like legitimate answers to an uninformed reader.
- **Incorrectness:** They must be definitively wrong with respect to the passage.
- **Diversity:** The three distractors should not be trivially similar to each other.
- **Grammatical consistency:** All options must share the same syntactic form.

### 6.3 Supervised Distractor Ranking Pipeline

Students implement a supervised pipeline using One-Hot Encoding and ML classifiers:

- **Step 1 — Candidate extraction:** Retrieve all candidate phrases from the passage using simple string matching and frequency-based word selection (no NLP tools required).
- **Step 2 — Feature engineering:** For each candidate compute One-Hot Encoding cosine similarity to the correct answer, character-level match score, and passage frequency. (TF-IDF cosine similarity may optionally be used.)
- **Step 3 — ML Ranker:** Train a Logistic Regression or Random Forest classifier to score each candidate; select top-3 non-answer candidates as distractors.

**Alternative approach using One-Hot Encoding + Cosine Similarity (TF-IDF optional):**
- Build a One-Hot Encoded vocabulary over the full training corpus. For each answer token, retrieve the top-N most co-occurring terms as synonym candidates.
- Re-rank candidates using cosine similarity scores computed from One-Hot Encoding representations.
- Apply a diversity penalty to ensure variation across the three distractors.

### 6.4 Extractive Hint Generation with ML Scoring

Two strategies for hint generation:

- **Extractive:** Score each sentence in the article by its relevance to the question (using cosine similarity of sentence embeddings), then surface the top-K sentences as ranked hints.
- **ML-scored:** Train a Logistic Regression on sentence features (keyword overlap, position in passage, sentence length) to score and rank sentences as hints — no neural network required.

### 6.5 Traditional ML Component for Distractor Selection

Implement **at least one** of the following:

| Approach | Description |
|----------|-------------|
| One-Hot Encoding + Cosine Similarity (TF-IDF: Optional) | Retrieve candidate phrases from the passage and re-rank by cosine similarity to the answer using One-Hot Encoding. Low-similarity high-frequency candidates become distractors. |
| Word2Vec Nearest Neighbours | Embed the correct answer with pre-trained Word2Vec (Google News). Retrieve the top-N nearest neighbours that are NOT extractable from the passage. |
| Frequency-Based Substitution | Identify high-frequency content words in the passage (nouns and proper nouns via simple frequency counting and One-Hot Encoding). Substitute the correct answer with similarly frequent but semantically distinct terms. |
| Rule-Based Hint Extraction | Apply a bag-of-important-words overlap heuristic: find passage sentences sharing the most content words with the question. Present them in descending relevance order. |

### 6.6 Evaluation Metrics for Model B

| Metric | Application |
|--------|-------------|
| Precision / Recall / F1 | Fraction of generated distractors that are plausible but incorrect (Precision); fraction of reference distractors recovered (Recall); harmonic mean (F1) |
| Confusion Matrix | Human evaluation (1–5 Likert scale): how believable is each distractor? |
| Accuracy | Fraction of test samples where the top-ranked distractor candidate is NOT the correct answer (distractor ranker accuracy) |
| Precision | Fraction of top-K ranked hint sentences that overlap with the gold key sentence; measures hint extraction quality |
| R² Score | For regression-based hint scorer: R² measures how well predicted sentence relevance scores correlate with true relevance labels |

---

## 7. TF-IDF Reference

> TF-IDF is an **optional** feature representation technique. The primary requirement is One-Hot Encoding. The following is reference material from the TF-IDF manual provided.

### 7.1 What TF-IDF Solves

Raw word counts reward common words (the, a, is) and ignore rare-but-important words. TF-IDF solves this by combining:

- **TF (Term Frequency):** How often a word appears in THIS document.
- **IDF (Inverse Document Frequency):** How rare the word is ACROSS ALL documents.

A word scores high in TF-IDF when it appears frequently in one document but rarely in the overall collection.

### 7.2 Formulas

**Term Frequency:**
```
TF(t, d) = (Number of times term t appears in document d)
           ─────────────────────────────────────────────
           (Total number of terms in document d)
```

**Inverse Document Frequency:**
```
IDF(t, D) = log( N / df(t) )

N     = total number of documents in the collection
df(t) = number of documents that contain term t
```

**Smoothed IDF (scikit-learn default):**
```
IDF(t, D) = log( (N + 1) / (df(t) + 1) ) + 1
```

**TF-IDF Score:**
```
TF-IDF(t, d, D) = TF(t, d) × IDF(t, D)
```

### 7.3 Cosine Similarity

Once documents are TF-IDF vectors, similarity is measured as:
```
cosine_similarity(A, B) = (A · B) / (||A|| × ||B||)
```

Cosine similarity is **length-independent** — it measures direction, not magnitude — making it ideal for text comparison.

### 7.4 Use Cases in This Project

| Use Case | Model | How TF-IDF Is Used |
|----------|-------|--------------------|
| Answer verification | Model A | Vectorize (article + question + option). Cosine similarity + TF-IDF scores become features for LR/SVM classifier. |
| Question generation | Model A | Score each sentence in article vs. correct answer by cosine similarity. Top sentence = question stem candidate. |
| Distractor candidates | Model B | Retrieve medium-similarity sentences from article as distractor source material. |
| Hint ranking | Model B | Rank article sentences by cosine similarity to question. Top = Hint 3, bottom = Hint 1. |
| Word overlap feature | Model A | Jaccard similarity between TF-IDF top-K terms of question and each option. |

### 7.5 Key TF-IDF Rules (Data Leakage Prevention)

- `fit_transform()` → **training set ONLY**
- `transform()` → **validation and test sets**
- Never call `fit_transform()` on test/val data — this causes data leakage and artificially inflated metrics.
- Always save the fitted vectorizer with joblib alongside the trained model.

### 7.6 TF-IDF vs. Other Representations

| Method | Captures Semantics | Speed | Use in This Project |
|--------|--------------------|-------|---------------------|
| Bag of Words | No | Very Fast | Baseline only |
| TF-IDF | No | Very Fast | Optional feature method |
| Word2Vec (avg) | Yes | Fast | Model B distractor generation |
| GloVe (avg) | Yes | Fast | Alternative to Word2Vec |
| BERT embeddings | Yes | Slow | **Out of scope — not allowed** |

### 7.7 TF-IDF Strengths & Limitations

**Strengths:**
- Simple to understand and implement
- Fast to compute
- Memory-efficient (sparse matrices)
- No training required — deterministic transformation
- Works well with linear classifiers (LR, SVM)
- Interpretable features

**Limitations:**
- No semantic understanding ('student' and 'pupil' treated as different)
- No word order ('dog bites man' = 'man bites dog')
- Out-of-vocabulary problem
- Poor at paraphrase detection

---

## 8. Streamlit UI Guide

### 8.1 Why Streamlit

Streamlit is the **recommended** UI framework. It allows building interactive ML web apps in pure Python — no HTML, CSS, or JavaScript required.

| Without Streamlit | With Streamlit |
|---|---|
| Learn Flask/Django + HTML/CSS/JS | Just write Python |
| Days or weeks to build a UI | Minutes to build a functional UI |
| Separate frontend and backend | Everything in one Python script |
| Complex deployment | One-command deploy with Streamlit Cloud |

### 8.2 Core Concepts

- Streamlit **re-runs your entire script** from top to bottom on every user interaction.
- Use `@st.cache_data` for functions that load or process data.
- Use `@st.cache_resource` for loading ML models, database connections, and other expensive-to-create resources.
- Use `st.session_state` to persist values across reruns.

### 8.3 Caching Rules

| Decorator | Use For | Behavior |
|-----------|---------|----------|
| `@st.cache_data` | DataFrames, arrays, dicts | Each user gets their own copy |
| `@st.cache_resource` | Models, DB connections, APIs | One shared instance for all users |

### 8.4 Layout Components

- `st.sidebar` — controls and filters (collapsible)
- `st.columns()` — side-by-side content
- `st.tabs()` — organize sections
- `st.expander()` — hide extra content

### 8.5 Key Best Practices

- `st.set_page_config()` must be the **very first** Streamlit call in your script.
- Provide default values for all widgets so the app works on first load.
- Use `st.sidebar` for controls, main area for results.
- Always cache data loading and model loading.
- Use `st.spinner()` for long operations.
- Do **not** use global variables to store state — use `st.session_state`.
- Do **not** load heavy files inside uncached functions.
- Do **not** hardcode file paths — use `os.path.join()` for cross-platform compatibility.
- Always handle the case where a file uploader has no file yet (check for `None`).

### 8.6 Deployment on Streamlit Community Cloud

1. Prepare `requirements.txt` with pinned versions.
2. Push code to a GitHub repository.
3. Go to https://share.streamlit.io and sign in with GitHub.
4. Click 'New app', select your repository, set main file path to `app.py`.
5. Click 'Deploy!' — app goes live in 1–3 minutes.

**Streamlit Community Cloud is free for public repositories with no time limits.**

### 8.7 Common Deployment Issues

| Issue | Cause | Fix |
|-------|-------|-----|
| ModuleNotFoundError | Package not in requirements.txt | Add the missing package |
| FileNotFoundError for model | Model file not in GitHub repo | Commit the models/ folder |
| App crashes on startup | Import error or syntax issue | Check logs in Streamlit Cloud dashboard |
| Slow loading | No caching used | Add `@st.cache_data` and `@st.cache_resource` |

---

## 9. User Interface Design Requirements

### 9.1 Platform Options

| Platform | Language | Best For | Difficulty |
|----------|----------|----------|------------|
| **Streamlit** | Python | Rapid ML prototypes | Easy ✅ Recommended |
| Gradio | Python | Model demos, sharing | Easy |
| PyQt5 | Python | Desktop native app | Medium |
| React + Flask | JS + Python | Full-stack web app | Hard |
| Tkinter | Python | Lightweight desktop | Easy |
| FastAPI + Jinja2 | Python | Web, minimal JS | Medium |

The UI platform choice must be **documented and justified** in the final report.

### 9.2 Required Screens

**Screen 1 — Article Input**
- A text area where the user can paste or upload a reading passage.
- Option to load a random sample from the RACE dataset for quick testing.
- A 'Submit' button that triggers both Model A and Model B inference.

**Screen 2 — Question & Answer Quiz View**
- Displays the generated (or RACE original) question.
- Shows four options (A, B, C, D) — one correct and three distractors from Model B.
- User selects an answer and clicks 'Check' — Model A verifier confirms correctness.
- Shows a colour-coded result (green = correct, red = incorrect) with explanation.

**Screen 3 — Hint Panel**
- A collapsible or tabbed panel showing graduated hints from Model B.
- Hint 1: most general clue; Hint 2: more specific; Hint 3: near-explicit.
- 'Reveal Answer' button only appears after the user has used all hints.

**Screen 4 — Developer / Analytics Dashboard**
- Model A performance: Accuracy, F1-Score, Precision, Recall, Confusion Matrix on the last N inferences.
- Model B performance: Precision, Recall, F1-Score, and Accuracy for distractor ranking.
- Inference time per request (latency tracking).
- A table or export button for logging session results to CSV.

### 9.3 UX Requirements

- The application must be **usable without reading a manual**.
- All error states (empty input, model failure) must display a **friendly message**.
- **Loading indicators** must be shown during model inference.
- The interface must be **accessible**: sufficient colour contrast, readable font sizes.
- The UI must make it clear to users **which answers are AI-generated** and that errors are possible.

---

## 10. Recommended Technical Stack

| Category | Library / Tool | Purpose |
|----------|---------------|---------|
| Classical ML | scikit-learn | Supervised, Unsupervised, Semi-Supervised models |
| Text Features | Gensim | Word2Vec, One-Hot Encoding, bag-of-words feature extraction (TF-IDF: optional) |
| Traditional ML | scikit-learn | Logistic Regression, SVM, Naive Bayes, RF |
| Gradient Boosting | XGBoost / LightGBM | Ensemble boosted classifiers |
| Embeddings | sentence-transformers | Semantic similarity for hint ranking |
| Data Handling | pandas / numpy | Dataset loading, feature matrices |
| Text Vectorization | scikit-learn One-Hot Encoder (TF-IDF: optional) | Bag-of-words feature engineering |
| Evaluation | scikit-learn metrics | F1, Precision, Recall, Confusion Matrix, RMSE, R² computation |
| Model Persistence | joblib / torch.save | Save and load trained models |
| UI — Option 1 | Streamlit | Python-native web app framework |
| UI — Option 2 | PyQt5 | Desktop GUI framework |
| UI — Option 3 | React + FastAPI | Full-stack web application |

---

## 11. Project Folder Structure

```
race_rc_project/
├── data/
│   ├── raw/                    # Original RACE CSV files
│   └── processed/              # Tokenized, feature-engineered data
├── models/
│   ├── model_a/
│   │   ├── neural/             # BERT / T5 checkpoints
│   │   └── traditional/        # Pickled sklearn models
│   └── model_b/
│       ├── neural/             # Distractor / hint model checkpoints
│       └── traditional/        # Pickled sklearn / word2vec models
├── src/
│   ├── preprocessing.py        # Dataset loading & feature engineering
│   ├── model_a_train.py        # Training script for Model A
│   ├── model_b_train.py        # Training script for Model B
│   ├── inference.py            # Unified inference API
│   └── evaluate.py             # Metric computation
├── ui/
│   ├── app.py                  # Streamlit / PyQt5 / FastAPI entry point
│   └── components/             # Reusable UI components
├── notebooks/
│   ├── EDA.ipynb               # Exploratory Data Analysis
│   └── experiments.ipynb       # Experiment tracking
├── tests/
│   └── test_inference.py       # Unit tests
├── requirements.txt
├── README.md
└── report/
    └── final_report.pdf
```

---

## 12. Implementation Plan & Milestones

The project is designed for a **2-week sprint**.

| Week(s) | Milestone | Deliverable |
|---------|-----------|-------------|
| Week 1, Days 1–2 | Data Exploration | EDA notebook: distributions, passage lengths, question types, answer balance. Summary statistics table. |
| Week 1, Days 3–4 | Preprocessing | preprocessing.py complete. Train/dev/test splits ready. One-Hot Encoding and embedding feature matrices saved. (TF-IDF matrices: optional.) |
| Week 1, Days 4–5 | Model A — Traditional ML | LR and SVM classifiers trained on One-Hot Encoding features. Accuracy + F1 reported on dev set. (TF-IDF features: optional.) |
| Week 2, Days 1–2 | Model A — Unsupervised/Semi-Supervised | Label Propagation or K-Means clustering implemented. Purity/Silhouette score reported. Comparison table vs. supervised ML. |
| Week 2, Day 3 | Model A — Ensemble | Soft-vote or stacking ensemble implemented. Final Model A results on test set. |
| Week 2, Day 3 | Model B — Traditional ML | One-Hot Encoding + cosine similarity distractor pipeline working. Word2Vec nearest-neighbour distractors evaluated using Precision, Recall and F1. (TF-IDF pipeline: optional.) |
| Week 2, Day 4 | Model B | ML-ranked distractor pipeline complete. Extractive hint scorer implemented and evaluated. |
| Week 2, Day 4 | UI Development | All four screens implemented. Models integrated. Error handling complete. |
| Week 2, Day 5 | Evaluation & Tuning | Full evaluation on RACE test set. Hyperparameter sweep. Human evaluation form completed. |
| Week 2, Day 5 | Final Submission | Final report (PDF). GitHub repo with README. 10-min demo video or live presentation. |

---

## 13. Grading Rubric

| Component | Marks | Key Criteria |
|-----------|-------|--------------|
| EDA & Preprocessing | **10 / 100** | Insightful visualizations; clean, documented pipeline |
| Model A — Traditional ML | **15 / 100** | ≥ 2 models, feature engineering, metric comparison table |
| Model A — Unsupervised / Semi-Supervised | **20 / 100** | At least one unsupervised or semi-supervised approach implemented and evaluated |
| Model A — Ensemble | **05 / 100** | Demonstrates improvement over individual models |
| Model B — Distractor Gen. | **15 / 100** | Plausible distractors; Precision, Recall, F1, and Confusion Matrix reported |
| Model B — Hint Gen. | **10 / 100** | Graduated hints that guide without revealing answer |
| User Interface | **15 / 100** | All 4 screens present; smooth UX; error handling |
| Final Report | **05 / 100** | Clear methodology, results, discussion, limitations |
| Code Quality | **05 / 100** | Readable, documented code; meaningful commit history |
| **TOTAL** | **100 / 100** | |

---

## 14. Constraints & Ethical Considerations

### 14.1 Technical Constraints

- All models must be trainable on a standard university GPU (e.g., NVIDIA RTX 3060 12 GB or Google Colab T4). Avoid architectures that require >24 GB VRAM.
- Inference for a single article + question must complete in **under 10 seconds** on the target hardware.
- The full training pipeline (all models) must be **reproducible from a single shell command or Jupyter notebook**.

### 14.2 Ethical Considerations

Students must reflect on and address all of the following in the final report:

- **Bias:** RACE passages come from Chinese school examinations. Consider whether cultural or linguistic bias in the dataset affects model generalization to other populations.
- **Accessibility:** The UI must be usable by students with visual impairments (sufficient contrast ratios, keyboard navigation).
- **Academic Integrity:** Generated questions must **not** be deployed in real exam settings without human review.
- **Model Transparency:** The UI must make it clear to users which answers are AI-generated and that errors are possible.

---

## 15. Deliverables Summary

### Submission Checklist

- [ ] GitHub repository (shared with instructor) — clean commit history
- [ ] `requirements.txt` with pinned versions
- [ ] `README.md` with setup, training, and run instructions
- [ ] EDA notebook (`notebooks/EDA.ipynb`)
- [ ] Trained model checkpoints (notebooks)
- [ ] Final report PDF (proper documentation in neat and paper style)
- [ ] 10-minute Live demo session
- [ ] Human evaluation forms (Rubric form)

---

## 16. Final Report Structure

1. Abstract (200 words max)
2. Introduction & Motivation
3. Related Work (cite at least **5 papers**)
4. Dataset Analysis
5. Model A: Design, Training, Results
6. Model B: Design, Training, Results
7. User Interface Description
8. Evaluation & Discussion
9. Limitations & Future Work
10. Conclusion
11. References

---

## 17. Suggested References

### Dataset
- Lai, G., Xie, Q., Liu, H., Yang, Y., & Hovy, E. (2017). RACE: Large-scale ReAding Comprehension Dataset From Examinations. *EMNLP 2017.*

### Question Generation
- Du, X., Shao, J., & Cardie, C. (2017). Learning to Ask: Neural Question Generation for Reading Comprehension. *ACL 2017.*
- Zhao, Y., Ni, X., Ding, Y., & Ke, Q. (2018). Paragraph-level Neural Question Generation with Maxout Pointer and Gated Self-attention Networks. *EMNLP 2018.*

### Distractor Generation
- Guo, Q., Zhu, X., Chao, W., Ye, Z. (2016). Generating Distractors for Reading Comprehension Questions from Real Examinations. *AAAI 2016.*
- Jiang, Y., & Lee, H.-Y. (2017). What Click-Through Data Can Tell Us About Distractor Quality. *BEA Workshop 2017.*

### Pre-trained Models
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *NAACL 2019.*
- Raffel, C. et al. (2020). Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer. *JMLR 2020.*

### Evaluation
- Papineni, K. et al. (2002). BLEU: a Method for Automatic Evaluation of Machine Translation. *ACL 2002.*
- Lin, C.-Y. (2004). ROUGE: A Package for Automatic Evaluation of Summaries. *ACL Workshop 2004.*

---

*Document compiled from: AL2002 Lab Project Documentation, TF-IDF Student Manual, and Streamlit Complete Beginner's Guide — BS (CS) Spring 2026, NUCES FAST Islamabad.*