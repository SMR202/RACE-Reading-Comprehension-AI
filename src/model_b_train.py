"""Train classical ML models for Model B distractors and hints."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import cross_val_score, train_test_split

from src.preprocessing import (
    build_candidate_features,
    build_hint_sentence_features,
    build_vocabulary,
    clean_text,
    extract_candidate_phrases,
    get_content_words,
    split_into_sentences,
    tokenize,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
MODEL_DIR = ROOT / "models" / "model_b" / "traditional"


def question_type(question: object) -> str:
    text = clean_text(question)
    if not text:
        return "unknown"
    first = text.split()[0]
    if first in {"who", "what", "where", "when", "why", "how", "which"}:
        return first
    return "other"


def answer_kind(text: object) -> str:
    raw = str(text)
    clean = clean_text(raw)
    tokens = clean.split()
    if any(ch.isdigit() for ch in raw):
        return "number"
    if len(tokens) >= 7:
        return "sentence"
    if len(tokens) <= 2:
        return "short"
    return "phrase"


def build_retriever_text(record: dict[str, object]) -> str:
    return " ".join(
        [
            str(record.get("article_keywords", "")),
            str(record.get("question", "")),
            str(record.get("correct_answer", "")),
            str(record.get("text", "")),
            str(record.get("question_type", "")),
            str(record.get("candidate_kind", "")),
        ]
    )


def load_train_df() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "train.csv", on_bad_lines="skip").dropna(
        subset=["article", "question", "A", "B", "C", "D", "answer"]
    )


def build_distractor_bank(df: pd.DataFrame, max_records: int | None = None) -> list[dict[str, object]]:
    """Store human-written RACE wrong options for retrieval at inference time."""
    records: list[dict[str, object]] = []
    source = df if max_records is None else df.head(max_records)
    for _, row in source.iterrows():
        correct_label = row["answer"]
        if correct_label not in {"A", "B", "C", "D"}:
            continue
        correct = str(row[correct_label])
        article_keywords = " ".join(get_content_words(row["article"])[:90])
        for label in ["A", "B", "C", "D"]:
            if label == correct_label:
                continue
            text = str(row[label]).strip()
            if not text:
                continue
            records.append(
                {
                    "text": text,
                    "source_id": str(row.get("id", "")),
                    "article_keywords": article_keywords,
                    "question": str(row["question"]),
                    "correct_answer": correct,
                    "question_type": question_type(row["question"]),
                    "answer_kind": answer_kind(correct),
                    "candidate_kind": answer_kind(text),
                    "answer_len": len(tokenize(correct)),
                    "candidate_len": len(tokenize(text)),
                }
            )
    return records


def save_distractor_bank_and_retriever(bank: list[dict[str, object]]) -> None:
    joblib.dump(bank, MODEL_DIR / "distractor_bank.pkl")
    vectorizer = TfidfVectorizer(
        max_features=12000,
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
    )
    texts = [build_retriever_text(record) for record in bank]
    matrix = vectorizer.fit_transform(texts)
    joblib.dump(
        {"records": bank, "vectorizer": vectorizer, "matrix": matrix},
        MODEL_DIR / "distractor_retriever.pkl",
    )


def build_distractor_training_data(
    df: pd.DataFrame,
    vocab: dict[str, int],
    n_rows: int = 8000,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    X: list[np.ndarray] = []
    y: list[int] = []
    sample = df.sample(min(n_rows, len(df)), random_state=random_state)
    rng = random.Random(random_state)

    for _, row in sample.iterrows():
        correct_label = row["answer"]
        if correct_label not in {"A", "B", "C", "D"}:
            continue
        article = row["article"]
        question = row["question"]
        correct = row[correct_label]
        options = {key: row[key] for key in ["A", "B", "C", "D"]}

        for key, text in options.items():
            if key == correct_label:
                continue
            X.append(build_candidate_features(str(text), str(correct), article, question, vocab))
            y.append(1)

        candidates = extract_candidate_phrases(article)
        rng.shuffle(candidates)
        negatives = 0
        correct_clean = clean_text(correct)
        option_cleans = {clean_text(v) for v in options.values()}
        for candidate in candidates:
            candidate_clean = clean_text(candidate)
            if not candidate_clean or candidate_clean in option_cleans:
                continue
            if candidate_clean in correct_clean or correct_clean in candidate_clean:
                continue
            X.append(build_candidate_features(candidate, str(correct), article, question, vocab))
            y.append(0)
            negatives += 1
            if negatives >= 3:
                break

    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int8)


def train_distractor_ranker(n_rows: int, max_vocab: int) -> RandomForestClassifier:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    train_df = load_train_df()

    print("Building Model B vocabulary...")
    vocab = build_vocabulary(train_df["article"].tolist(), max_vocab=max_vocab)
    joblib.dump(vocab, MODEL_DIR / "vocab_b.pkl")

    print("Building human-written distractor bank...")
    bank = build_distractor_bank(train_df)
    save_distractor_bank_and_retriever(bank)
    print(f"Distractor bank records: {len(bank)}")

    print("Building distractor training data...")
    X, y = build_distractor_training_data(train_df, vocab, n_rows=n_rows)
    print(f"Distractor data: {X.shape}; positive rate: {y.mean():.3f}")

    lr = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")
    rf = RandomForestClassifier(
        n_estimators=160,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    lr.fit(X_train, y_train)
    rf.fit(X_train, y_train)

    for name, model in [("Logistic Regression", lr), ("Random Forest", rf)]:
        pred = model.predict(X_val)
        print(f"\n{name}")
        print("F1:", f1_score(y_val, pred))
        print(confusion_matrix(y_val, pred))
        print(classification_report(y_val, pred, digits=3))

    try:
        cv_f1 = cross_val_score(rf, X, y, cv=3, scoring="f1", n_jobs=-1).mean()
        print(f"Random Forest 3-fold F1: {cv_f1:.3f}")
    except Exception as exc:
        print(f"Cross-validation skipped: {exc}")

    joblib.dump(rf, MODEL_DIR / "distractor_ranker.pkl")
    joblib.dump(lr, MODEL_DIR / "distractor_ranker_lr.pkl")
    print(f"Saved distractor models to {MODEL_DIR}")
    return rf


def build_hint_training_data(
    df: pd.DataFrame,
    vocab: dict[str, int],
    n_rows: int = 4000,
) -> tuple[np.ndarray, np.ndarray]:
    X: list[np.ndarray] = []
    y: list[int] = []
    sample = df.sample(min(n_rows, len(df)), random_state=42)

    for _, row in sample.iterrows():
        correct_label = row["answer"]
        if correct_label not in {"A", "B", "C", "D"}:
            continue
        article = row["article"]
        question = row["question"]
        correct = row[correct_label]
        answer_tokens = set(tokenize(correct))
        sentences = split_into_sentences(article)

        for idx, sentence in enumerate(sentences):
            features = build_hint_sentence_features(sentence, question, article, vocab, idx, len(sentences))
            sentence_tokens = set(tokenize(sentence))
            overlap = len(answer_tokens & sentence_tokens) / max(len(answer_tokens), 1)
            X.append(features)
            y.append(1 if overlap > 0.35 else 0)

    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int8)


def train_hint_scorer(n_rows: int) -> LogisticRegression:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    train_df = load_train_df()
    vocab_path = MODEL_DIR / "vocab_b.pkl"
    if vocab_path.exists():
        vocab = joblib.load(vocab_path)
    else:
        vocab = build_vocabulary(train_df["article"].tolist(), max_vocab=5000)
        joblib.dump(vocab, vocab_path)

    print("Building hint training data...")
    X, y = build_hint_training_data(train_df, vocab, n_rows=n_rows)
    print(f"Hint data: {X.shape}; positive rate: {y.mean():.3f}")

    scorer = LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5)
    scorer.fit(X, y)

    pred = scorer.predict(X)
    print(confusion_matrix(y, pred))
    print(classification_report(y, pred, digits=3))

    joblib.dump(scorer, MODEL_DIR / "hint_scorer.pkl")
    print(f"Saved hint scorer to {MODEL_DIR / 'hint_scorer.pkl'}")
    return scorer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Model B classical ML models.")
    parser.add_argument("--distractor-rows", type=int, default=8000)
    parser.add_argument("--hint-rows", type=int, default=4000)
    parser.add_argument("--max-vocab", type=int, default=5000)
    parser.add_argument("--skip-distractor", action="store_true")
    parser.add_argument("--skip-hints", action="store_true")
    parser.add_argument("--build-bank-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.build_bank_only:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        train_df = load_train_df()
        bank = build_distractor_bank(train_df)
        save_distractor_bank_and_retriever(bank)
        print(f"Saved {len(bank)} distractor-bank records and retriever to {MODEL_DIR}")
        return
    if not args.skip_distractor:
        train_distractor_ranker(args.distractor_rows, args.max_vocab)
    if not args.skip_hints:
        train_hint_scorer(args.hint_rows)


if __name__ == "__main__":
    main()
