"""Local Model A training and inference utilities.

This file adapts the partner-provided `model_a_final.txt` Colab workflow into a
runnable project module. It keeps the same classical-ML design: answer
verification with TF-IDF/OHE-style features, multiple supervised models,
ensembles, exact-match evaluation, and template-based question generation.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, lil_matrix
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.naive_bayes import ComplementNB
from sklearn.semi_supervised import LabelPropagation
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
MODEL_DIR = ROOT / "models" / "model_a" / "traditional"
UNSUP_DIR = ROOT / "models" / "model_a" / "unsupervised"

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "to", "of", "in", "for",
    "on", "with", "at", "by", "from", "as", "into", "through", "and",
    "or", "but", "not", "that", "this", "which", "who", "what", "where",
    "when", "why", "how", "it", "its", "he", "she", "they", "we", "you",
    "i", "my", "your", "their", "our", "his", "her",
}


def clean_text(text: object) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["article", "question", "A", "B", "C", "D"]:
        df[col] = df[col].map(clean_text)
    return df


def load_race_data(sample: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(DATA_DIR / "train.csv", on_bad_lines="skip").dropna(
        subset=["article", "question", "A", "B", "C", "D", "answer"]
    )
    val_df = pd.read_csv(DATA_DIR / "val.csv", on_bad_lines="skip").dropna(
        subset=["article", "question", "A", "B", "C", "D", "answer"]
    )
    test_df = pd.read_csv(DATA_DIR / "test.csv", on_bad_lines="skip").dropna(
        subset=["article", "question", "A", "B", "C", "D", "answer"]
    )
    if sample:
        train_df = train_df.sample(min(sample, len(train_df)), random_state=42).reset_index(drop=True)
    return train_df, val_df, test_df


def build_combined_text(row: pd.Series, option_col: str) -> str:
    return f"{row['article']} {row['article']} {row['question']} {row[option_col]}"


def expand_to_binary(df: pd.DataFrame) -> tuple[list[str], np.ndarray, list[dict[str, Any]]]:
    texts: list[str] = []
    labels: list[int] = []
    meta: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        correct = row["answer"]
        if correct not in {"A", "B", "C", "D"}:
            continue
        for opt in ["A", "B", "C", "D"]:
            texts.append(build_combined_text(row, opt))
            labels.append(1 if opt == correct else 0)
            meta.append({"idx": idx, "option": opt, "correct": correct})
    return texts, np.asarray(labels, dtype=np.int8), meta


def build_vocab(texts: list[str], max_vocab: int = 5000) -> tuple[list[str], dict[str, int]]:
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(clean_text(text).split())
    vocab = [word for word, _ in counter.most_common(max_vocab)]
    return vocab, {word: idx for idx, word in enumerate(vocab)}


def one_hot_encode_texts(texts: list[str], word2idx: dict[str, int]) -> csr_matrix:
    matrix = lil_matrix((len(texts), len(word2idx)), dtype=np.float32)
    for row_idx, text in enumerate(texts):
        for word in set(clean_text(text).split()):
            col_idx = word2idx.get(word)
            if col_idx is not None:
                matrix[row_idx, col_idx] = 1.0
    return matrix.tocsr()


def train_and_report(name: str, model: Any, X_train, y_train, X_val, y_val) -> dict[str, Any]:
    print(f"\nTraining {name}...")
    start = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - start
    pred = model.predict(X_val)
    metrics = {
        "name": name,
        "accuracy": float(accuracy_score(y_val, pred)),
        "macro_f1": float(f1_score(y_val, pred, average="macro")),
        "precision": float(precision_score(y_val, pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_val, pred, average="macro", zero_division=0)),
        "train_time_seconds": round(train_time, 2),
        "confusion_matrix": confusion_matrix(y_val, pred).tolist(),
    }
    print(json.dumps(metrics, indent=2))
    print(classification_report(y_val, pred, digits=3))
    return metrics


def exact_match_evaluation(model: Any, vectorizer: TfidfVectorizer, df: pd.DataFrame, n_samples: int = 300) -> float:
    sample_df = df.sample(min(n_samples, len(df)), random_state=42)
    correct_count = 0
    for _, row in sample_df.iterrows():
        scores: dict[str, float] = {}
        for opt in ["A", "B", "C", "D"]:
            X = vectorizer.transform([build_combined_text(row, opt)])
            if hasattr(model, "predict_proba"):
                scores[opt] = float(model.predict_proba(X)[0][1])
            elif hasattr(model, "decision_function"):
                raw = float(model.decision_function(X)[0])
                scores[opt] = float(1.0 / (1.0 + np.exp(-raw)))
            else:
                scores[opt] = float(model.predict(X)[0])
        if max(scores, key=scores.get) == row["answer"]:
            correct_count += 1
    return correct_count / max(len(sample_df), 1)


def run_unsupervised_baselines(X_train, y_train, X_val, y_val, sample_size: int = 2500) -> dict[str, float]:
    UNSUP_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    idx = rng.choice(X_train.shape[0], size=min(sample_size, X_train.shape[0]), replace=False)
    X_sample = X_train[idx]
    y_sample = y_train[idx]
    metrics: dict[str, float] = {}

    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    kmeans_labels = kmeans.fit_predict(X_sample)
    metrics["kmeans_silhouette"] = float(
        silhouette_score(X_sample, kmeans_labels) if len(set(kmeans_labels)) > 1 else 0.0
    )
    joblib.dump(kmeans, UNSUP_DIR / "kmeans.pkl")

    components = min(50, max(2, X_sample.shape[1] - 1))
    svd = TruncatedSVD(n_components=components, random_state=42)
    X_reduced = svd.fit_transform(X_sample)
    gmm = GaussianMixture(n_components=4, random_state=42, max_iter=100)
    gmm_labels = gmm.fit_predict(X_reduced)
    metrics["gmm_silhouette"] = float(
        silhouette_score(X_reduced, gmm_labels) if len(set(gmm_labels)) > 1 else 0.0
    )
    joblib.dump({"gmm": gmm, "svd": svd}, UNSUP_DIR / "gmm.pkl")

    lp_svd = TruncatedSVD(n_components=min(35, components), random_state=42)
    X_dense = lp_svd.fit_transform(X_sample)
    y_partial = y_sample.copy().astype(int)
    mask = rng.random(len(y_partial)) > 0.1
    y_partial[mask] = -1
    label_prop = LabelPropagation(kernel="knn", n_neighbors=7, max_iter=500)
    label_prop.fit(X_dense, y_partial)
    val_idx = rng.choice(X_val.shape[0], size=min(1000, X_val.shape[0]), replace=False)
    pred = label_prop.predict(lp_svd.transform(X_val[val_idx]))
    metrics["label_propagation_accuracy"] = float(accuracy_score(y_val[val_idx], pred))
    metrics["label_propagation_macro_f1"] = float(f1_score(y_val[val_idx], pred, average="macro"))
    joblib.dump({"lp": label_prop, "svd": lp_svd}, UNSUP_DIR / "label_propagation.pkl")
    return metrics


def extract_keywords_ohe(text: str, word2idx: dict[str, int], top_n: int = 5) -> list[str]:
    words = clean_text(text).split()
    keywords = [w for w in words if w in word2idx and w not in STOPWORDS and len(w) > 3]
    return sorted(set(keywords), key=len, reverse=True)[:top_n]


def _sentence_score(sentence: str, correct_answer: str, word2idx: dict[str, int]) -> float:
    sent_keywords = set(extract_keywords_ohe(sentence, word2idx))
    answer_keywords = set(extract_keywords_ohe(correct_answer, word2idx))
    if not sent_keywords or not answer_keywords:
        return 0.0
    return len(sent_keywords & answer_keywords) / len(sent_keywords | answer_keywords)


def _apply_wh_template(sentence: str) -> str:
    words = sentence.strip().split()
    if not words:
        return "What is the passage mainly about?"
    lowered = sentence.lower()
    if any(w in lowered for w in ["city", "country", "school", "place", "room", "where"]):
        wh = "Where"
    elif any(w in lowered for w in ["year", "month", "day", "time", "when"]):
        wh = "When"
    elif any(w in lowered for w in ["because", "reason", "why"]):
        wh = "Why"
    elif any(w[:1].isupper() and len(w) > 2 for w in words[1:]):
        wh = "Who"
    else:
        wh = "What"
    tail = " ".join(words[:8]).rstrip(".,;:").lower()
    return f"{wh} {tail}?"


def generate_questions_from_article(
    article: str,
    correct_answer: str,
    word2idx: dict[str, int] | None = None,
    vectorizer: TfidfVectorizer | None = None,
    n_questions: int = 3,
) -> list[tuple[str, str]]:
    word2idx = word2idx or {}
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", str(article)) if len(s.split()) > 5]
    if not sentences:
        return [("What is the passage mainly about?", correct_answer)]

    scored: list[tuple[str, float]] = []
    for sentence in sentences:
        score = _sentence_score(sentence, correct_answer, word2idx)
        if vectorizer is not None:
            try:
                sent_vec = vectorizer.transform([clean_text(sentence)])
                ans_vec = vectorizer.transform([clean_text(correct_answer)])
                denom = np.linalg.norm(sent_vec.data) * np.linalg.norm(ans_vec.data)
                tfidf_score = 0.0 if denom == 0 else float(sent_vec.multiply(ans_vec).sum() / denom)
                score += 0.5 * tfidf_score
            except Exception:
                pass
        scored.append((sentence, score))

    selected: list[tuple[str, float]] = []
    for sentence, score in sorted(scored, key=lambda item: item[1], reverse=True):
        sentence_words = set(clean_text(sentence).split())
        if any(len(sentence_words & set(clean_text(s).split())) / max(len(sentence_words), 1) > 0.6 for s, _ in selected):
            continue
        selected.append((sentence, score))
        if len(selected) >= n_questions:
            break

    selected = selected or scored[:n_questions]
    if len(selected) < n_questions:
        selected_sentences = {sentence for sentence, _score in selected}
        for sentence, score in scored:
            if sentence in selected_sentences:
                continue
            selected.append((sentence, score))
            selected_sentences.add(sentence)
            if len(selected) >= n_questions:
                break
    questions: list[tuple[str, str]] = []
    for sentence, _score in selected[:n_questions]:
        answer_words = [w for w in clean_text(sentence).split() if w not in STOPWORDS and len(w) > 3]
        answer = " ".join(answer_words[:6]) if answer_words else correct_answer
        questions.append((_apply_wh_template(sentence), answer))
    while len(questions) < n_questions:
        questions.append(("What is an important detail from the passage?", correct_answer))
    return questions


class ModelAInference:
    """Inference wrapper compatible with artifacts created by this module."""

    def __init__(self, model_dir: Path | str = MODEL_DIR):
        self.model_dir = Path(model_dir)
        self.vectorizer = joblib.load(self.model_dir / "tfidf_vectorizer.pkl")
        self.lr = joblib.load(self.model_dir / "logistic_regression.pkl")
        vocab_data = joblib.load(self.model_dir / "ohe_vocab.pkl")
        self.word2idx = vocab_data.get("word2idx", vocab_data.get("vocab", {}))
        ensemble_path = self.model_dir / "soft_voting_ensemble.pkl"
        self.primary_model = joblib.load(ensemble_path) if ensemble_path.exists() else self.lr

    def verify_answer(self, article: str, question: str, option_text: str) -> float:
        combined = f"{clean_text(article)} {clean_text(article)} {clean_text(question)} {clean_text(option_text)}"
        X = self.vectorizer.transform([combined])
        if hasattr(self.primary_model, "predict_proba"):
            return float(self.primary_model.predict_proba(X)[0][1])
        raw = float(self.primary_model.decision_function(X)[0])
        return float(1.0 / (1.0 + np.exp(-raw)))

    def predict_best_answer(self, article: str, question: str, options: dict[str, str]) -> tuple[str, dict[str, float]]:
        raw_scores = {label: self.verify_answer(article, question, text) for label, text in options.items()}
        # Widen spread for demo via soft temperature scaling and normalise to sum to 1.0
        values = list(raw_scores.values())
        temperature = 0.02 if max(values) - min(values) < 0.1 else 0.5
        exp_scores = np.exp((np.array(values) - np.max(values)) / temperature)
        softmax_scores = exp_scores / np.sum(exp_scores)
        scores = {label: float(softmax_scores[i]) for i, label in enumerate(raw_scores.keys())}
        return max(scores, key=scores.get), scores

    def generate_questions(self, article: str, correct_answer: str, n: int = 3) -> list[tuple[str, str]]:
        return generate_questions_from_article(article, correct_answer, self.word2idx, self.vectorizer, n)


def train_model_a(
    train_rows: int = 10000,
    val_rows: int = 2000,
    max_features: int = 10000,
    ohe_vocab_size: int = 5000,
    run_unsupervised: bool = True,
) -> dict[str, Any]:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    UNSUP_DIR.mkdir(parents=True, exist_ok=True)

    train_df, val_df, _test_df = load_race_data(sample=train_rows)
    if val_rows:
        val_df = val_df.sample(min(val_rows, len(val_df)), random_state=42).reset_index(drop=True)
    train_df = clean_dataframe(train_df)
    val_df = clean_dataframe(val_df)

    train_texts, y_train, _ = expand_to_binary(train_df)
    val_texts, y_val, _ = expand_to_binary(val_df)
    print(f"Expanded Model A data: train={len(train_texts)}, val={len(val_texts)}")

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        stop_words="english",
        sublinear_tf=True,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
    )
    X_train = vectorizer.fit_transform(train_texts)
    X_val = vectorizer.transform(val_texts)
    joblib.dump(vectorizer, MODEL_DIR / "tfidf_vectorizer.pkl")

    vocab, word2idx = build_vocab(train_texts, max_vocab=ohe_vocab_size)
    joblib.dump({"vocab": vocab, "word2idx": word2idx}, MODEL_DIR / "ohe_vocab.pkl")
    X_train_ohe = one_hot_encode_texts(train_texts, word2idx)
    joblib.dump({"shape": X_train_ohe.shape, "note": "OHE vocabulary saved in ohe_vocab.pkl"}, MODEL_DIR / "ohe_features_info.pkl")

    metrics: dict[str, Any] = {"supervised": {}, "exact_match": {}, "unsupervised": {}}

    lr = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", solver="liblinear", random_state=42)
    metrics["supervised"]["logistic_regression"] = train_and_report("Logistic Regression", lr, X_train, y_train, X_val, y_val)
    joblib.dump(lr, MODEL_DIR / "logistic_regression.pkl")
    joblib.dump(lr, MODEL_DIR / "lr_classifier.pkl")

    svm = LinearSVC(C=1.0, max_iter=3000, class_weight="balanced", random_state=42)
    metrics["supervised"]["svm"] = train_and_report("Linear SVM", svm, X_train, y_train, X_val, y_val)
    joblib.dump(svm, MODEL_DIR / "svm.pkl")
    joblib.dump(svm, MODEL_DIR / "svm_classifier.pkl")

    nb = ComplementNB(alpha=0.1)
    metrics["supervised"]["naive_bayes"] = train_and_report("Complement Naive Bayes", nb, X_train, y_train, X_val, y_val)
    joblib.dump(nb, MODEL_DIR / "naive_bayes.pkl")

    svd_components = min(100, max(2, X_train.shape[1] - 1), max(2, X_train.shape[0] - 1))
    svd = TruncatedSVD(n_components=svd_components, random_state=42)
    X_train_dense = svd.fit_transform(X_train)
    X_val_dense = svd.transform(X_val)
    rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced", n_jobs=-1)
    metrics["supervised"]["random_forest"] = train_and_report("Random Forest", rf, X_train_dense, y_train, X_val_dense, y_val)
    joblib.dump(rf, MODEL_DIR / "random_forest.pkl")
    joblib.dump(svd, MODEL_DIR / "svd_for_rf.pkl")

    ensemble = VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", solver="liblinear", random_state=42)),
            ("nb", ComplementNB(alpha=0.1)),
        ],
        voting="soft",
        n_jobs=-1,
    )
    metrics["supervised"]["soft_voting_ensemble"] = train_and_report("Soft Voting Ensemble", ensemble, X_train, y_train, X_val, y_val)
    joblib.dump(ensemble, MODEL_DIR / "soft_voting_ensemble.pkl")

    if len(y_train) <= 50000:
        stacking = StackingClassifier(
            estimators=[
                ("lr", LogisticRegression(C=1.0, max_iter=500, solver="liblinear", random_state=42)),
                ("nb", ComplementNB(alpha=0.1)),
            ],
            final_estimator=LogisticRegression(C=1.0, max_iter=500, random_state=42),
            cv=3,
            n_jobs=-1,
        )
        metrics["supervised"]["stacking_ensemble"] = train_and_report("Stacking Ensemble", stacking, X_train, y_train, X_val, y_val)
        joblib.dump(stacking, MODEL_DIR / "stacking_ensemble.pkl")

    primary_model = ensemble
    metrics["exact_match"]["soft_voting_ensemble"] = exact_match_evaluation(primary_model, vectorizer, val_df)
    metrics["exact_match"]["logistic_regression"] = exact_match_evaluation(lr, vectorizer, val_df)

    if run_unsupervised:
        metrics["unsupervised"] = run_unsupervised_baselines(X_train, y_train, X_val, y_val)

    demo_row = val_df.iloc[0]
    metrics["generated_question_demo"] = generate_questions_from_article(
        demo_row["article"], demo_row[demo_row["answer"]], word2idx, vectorizer, n_questions=3
    )

    with open(MODEL_DIR / "model_a_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    print(f"Saved Model A artifacts to {MODEL_DIR}")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train local Model A artifacts from model_a_final.txt design.")
    parser.add_argument("--rows", type=int, default=10000, help="Training rows sampled from RACE train.csv.")
    parser.add_argument("--val-rows", type=int, default=2000, help="Validation rows sampled from RACE val.csv.")
    parser.add_argument("--max-features", type=int, default=10000)
    parser.add_argument("--ohe-vocab-size", type=int, default=5000)
    parser.add_argument("--skip-unsupervised", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_model_a(
        train_rows=args.rows,
        val_rows=args.val_rows,
        max_features=args.max_features,
        ohe_vocab_size=args.ohe_vocab_size,
        run_unsupervised=not args.skip_unsupervised,
    )


if __name__ == "__main__":
    main()
