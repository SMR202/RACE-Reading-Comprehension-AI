"""Inference helpers for Model B distractor and hint generation."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.preprocessing import (
    build_candidate_features,
    build_hint_sentence_features,
    build_vocabulary,
    clean_text,
    extract_candidate_phrases,
    get_content_words,
    jaccard_similarity,
    split_into_sentences,
    tokenize,
)


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "model_b" / "traditional"
DATA_DIR = ROOT / "data" / "raw"

COLOR_WORDS = [
    "black", "white", "brown", "green", "red", "blue", "yellow", "orange",
    "purple", "pink", "gray", "grey", "gold", "silver",
]


def load_model_b() -> tuple[Any | None, Any | None, dict[str, int]]:
    """Load ranker, hint scorer, and vocab; missing models are allowed."""
    ranker_path = MODEL_DIR / "distractor_ranker.pkl"
    hint_path = MODEL_DIR / "hint_scorer.pkl"
    vocab_path = MODEL_DIR / "vocab_b.pkl"

    vocab: dict[str, int]
    if vocab_path.exists():
        vocab = joblib.load(vocab_path)
    else:
        vocab = _fallback_vocab()

    ranker = joblib.load(ranker_path) if ranker_path.exists() else None
    hint_scorer = joblib.load(hint_path) if hint_path.exists() else None
    return ranker, hint_scorer, vocab


def _fallback_vocab() -> dict[str, int]:
    try:
        import pandas as pd

        train_path = DATA_DIR / "train.csv"
        if train_path.exists():
            df = pd.read_csv(train_path, usecols=["article"], nrows=3000)
            return build_vocabulary(df["article"].tolist(), max_vocab=4000)
    except Exception:
        pass
    return {}


@lru_cache(maxsize=1)
def _load_distractor_bank() -> tuple[dict[str, object], ...]:
    bank_path = MODEL_DIR / "distractor_bank.pkl"
    if not bank_path.exists():
        return tuple()
    try:
        records = joblib.load(bank_path)
    except Exception:
        return tuple()
    return tuple(records)


@lru_cache(maxsize=1)
def _load_distractor_index() -> dict[tuple[str, str], tuple[dict[str, object], ...]]:
    index: dict[tuple[str, str], list[dict[str, object]]] = {}
    for record in _load_distractor_bank():
        cand_kind = str(record.get("candidate_kind", "unknown"))
        q_type = str(record.get("question_type", "unknown"))
        index.setdefault((cand_kind, q_type), []).append(record)
        index.setdefault((cand_kind, "*"), []).append(record)
    return {key: tuple(value) for key, value in index.items()}


@lru_cache(maxsize=1)
def _load_distractor_retriever() -> dict[str, object] | None:
    path = MODEL_DIR / "distractor_retriever.pkl"
    if not path.exists():
        return None
    try:
        return joblib.load(path)
    except Exception:
        return None


def _question_type(question: object) -> str:
    text = clean_text(question)
    if not text:
        return "unknown"
    first = text.split()[0]
    if first in {"who", "what", "where", "when", "why", "how", "which"}:
        return first
    return "other"


def _answer_kind(text: object) -> str:
    raw = str(text)
    tokens = tokenize(raw)
    if any(ch.isdigit() for ch in raw):
        return "number"
    if len(tokens) >= 7:
        return "sentence"
    if len(tokens) <= 2:
        return "short"
    return "phrase"


def _predict_positive_proba(model: Any, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        raw = model.decision_function(X)
        return 1.0 / (1.0 + np.exp(-raw))
    return np.ones(X.shape[0], dtype=np.float32) * 0.5


def _heuristic_distractor_score(candidate: str, correct_answer: str, article: str, question: str) -> float:
    cand = set(get_content_words(candidate))
    ans = set(get_content_words(correct_answer))
    q = set(get_content_words(question))
    art = tokenize(article)
    if not cand:
        return 0.0
    frequency = sum(1 for token in art if token in cand) / max(len(art), 1)
    answer_overlap = jaccard_similarity(cand, ans)
    question_overlap = jaccard_similarity(cand, q)
    length_score = 1.0 - min(abs(len(cand) - max(len(ans), 1)) / 6.0, 1.0)
    return 0.35 * question_overlap + 0.25 * length_score + 0.25 * frequency + 0.15 * (1.0 - answer_overlap)


def _curated_candidates(correct_answer: str) -> list[tuple[str, float]]:
    answer = clean_text(correct_answer)
    if answer in COLOR_WORDS:
        return [(word.title(), 2.0) for word in COLOR_WORDS if word != answer][:8]
    if answer in {"true", "false"}:
        return [(word.title(), 2.0) for word in ["true", "false"] if word != answer]
    if answer in {"yes", "no"}:
        return [(word.title(), 2.0) for word in ["yes", "no"] if word != answer]
    return []


def _looks_clean_candidate(text: str) -> bool:
    stripped = str(text).strip()
    if len(stripped) < 2:
        return False
    noisy = sum(1 for ch in stripped if not (ch.isalnum() or ch.isspace() or ch in ".,;:'\"?!()-"))
    if noisy / max(len(stripped), 1) > 0.05:
        return False
    tokens = tokenize(stripped)
    if not tokens:
        return False
    if len(tokens) == 1 and len(tokens[0]) <= 2:
        return False
    if len(tokens) == 1 and stripped.endswith("."):
        return False
    return True


def _bank_candidates(article: str, question: str, correct_answer: str, limit: int = 500) -> list[tuple[str, float]]:
    retrieved = _retriever_candidates(article, question, correct_answer, limit=limit)
    if retrieved:
        return retrieved

    index = _load_distractor_index()
    if not index:
        return []

    q_type = _question_type(question)
    ans_kind = _answer_kind(correct_answer)
    ans_len = max(len(tokenize(correct_answer)), 1)
    q_words = set(get_content_words(question))
    correct_clean = clean_text(correct_answer)
    scored: list[tuple[str, float]] = []

    pool: list[dict[str, object]] = []
    pool.extend(index.get((ans_kind, q_type), ()))
    pool.extend(index.get((ans_kind, "*"), ()))
    if ans_kind == "sentence":
        pool.extend(index.get(("phrase", q_type), ()))
    elif ans_kind == "phrase":
        pool.extend(index.get(("sentence", q_type), ()))

    max_pool = 12000
    pool = pool[:max_pool]

    for record in pool:
        text = str(record.get("text", "")).strip()
        text_clean = clean_text(text)
        if not text_clean:
            continue
        if text_clean == correct_clean or text_clean in correct_clean or correct_clean in text_clean:
            continue

        cand_kind = str(record.get("candidate_kind", _answer_kind(text)))
        cand_len = int(record.get("candidate_len", len(tokenize(text))))

        if ans_kind == "number" and cand_kind != "number":
            continue
        if ans_kind == "sentence" and cand_len < 4:
            continue
        if ans_kind == "phrase" and cand_len < max(2, ans_len - 3):
            continue
        if ans_kind == "short" and cand_len > 5:
            continue

        rec_q_type = str(record.get("question_type", "unknown"))
        rec_q_words = set(get_content_words(str(record.get("question", ""))))
        q_sim = jaccard_similarity(q_words, rec_q_words)
        len_bonus = max(0.0, 1.0 - abs(cand_len - ans_len) / max(ans_len + 4, 1))
        kind_bonus = 1.0 if cand_kind == ans_kind else 0.35
        q_type_bonus = 1.0 if rec_q_type == q_type else 0.25
        score = 0.45 * kind_bonus + 0.25 * q_type_bonus + 0.20 * len_bonus + 0.10 * q_sim
        scored.append((text, score))

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:limit]


def _retriever_candidates(article: str, question: str, correct_answer: str, limit: int = 500) -> list[tuple[str, float]]:
    retriever = _load_distractor_retriever()
    if retriever is None:
        return []

    records = retriever["records"]
    vectorizer = retriever["vectorizer"]
    matrix = retriever["matrix"]
    q_type = _question_type(question)
    ans_kind = _answer_kind(correct_answer)
    ans_len = max(len(tokenize(correct_answer)), 1)
    correct_clean = clean_text(correct_answer)

    article_keywords = " ".join(get_content_words(article)[:90])
    query = f"{article_keywords} {question} {correct_answer} {q_type} {ans_kind}"
    q_vec = vectorizer.transform([query])
    sims = (matrix @ q_vec.T).toarray().ravel()
    top_n = min(5000, sims.shape[0])
    if top_n == 0:
        return []
    top_idx = np.argpartition(sims, -top_n)[-top_n:]
    top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]

    scored: list[tuple[str, float]] = []
    seen: set[str] = set()
    for idx in top_idx:
        record = records[int(idx)]
        text = str(record.get("text", "")).strip()
        text_clean = clean_text(text)
        if not text_clean or text_clean in seen:
            continue
        if text_clean == correct_clean or text_clean in correct_clean or correct_clean in text_clean:
            continue
        seen.add(text_clean)

        cand_kind = str(record.get("candidate_kind", _answer_kind(text)))
        cand_len = int(record.get("candidate_len", len(tokenize(text))))
        if ans_kind == "number" and cand_kind != "number":
            continue
        if ans_kind == "sentence" and cand_len < 4:
            continue
        if ans_kind == "phrase" and cand_len < max(2, ans_len - 3):
            continue
        if ans_kind == "short" and cand_len > 5:
            continue

        rec_q_type = str(record.get("question_type", "unknown"))
        len_bonus = max(0.0, 1.0 - abs(cand_len - ans_len) / max(ans_len + 4, 1))
        kind_bonus = 1.0 if cand_kind == ans_kind else 0.25
        q_type_bonus = 1.0 if rec_q_type == q_type else 0.25
        score = float(sims[idx]) + 0.25 * kind_bonus + 0.15 * q_type_bonus + 0.10 * len_bonus
        scored.append((text, score))
        if len(scored) >= limit:
            break

    return scored


def get_distractors(
    article: str,
    question: str,
    correct_answer: str,
    ranker: Any | None,
    vocab: dict[str, int],
    n: int = 3,
) -> list[str]:
    curated = _curated_candidates(correct_answer)
    bank_candidates = _bank_candidates(article, question, correct_answer)
    candidates = [text for text, _bonus in curated] + [text for text, _bonus in bank_candidates] + extract_candidate_phrases(article)
    bank_bonus = {clean_text(text): bonus for text, bonus in bank_candidates}
    bank_bonus.update({clean_text(text): bonus for text, bonus in curated})
    correct_clean = clean_text(correct_answer)
    filtered: list[str] = []
    filtered_bonuses: list[float] = []
    seen: set[str] = set()

    for candidate in candidates:
        candidate_clean = clean_text(candidate)
        if not candidate_clean or candidate_clean in seen:
            continue
        if not _looks_clean_candidate(candidate):
            continue
        if candidate_clean == correct_clean:
            continue
        if candidate_clean in correct_clean or correct_clean in candidate_clean:
            continue
        if len(candidate_clean.split()) > 6:
            if candidate_clean not in bank_bonus:
                continue
        if len(candidate_clean.split()) > 18:
            continue
        seen.add(candidate_clean)
        filtered.append(candidate)
        filtered_bonuses.append(bank_bonus.get(candidate_clean, 0.0))

    if not filtered:
        return _pad_distractors([], n)

    if ranker is not None and vocab:
        features = np.asarray(
            [build_candidate_features(c, correct_answer, article, question, vocab) for c in filtered],
            dtype=np.float32,
        )
        scores = _predict_positive_proba(ranker, features)
    else:
        scores = np.asarray(
            [_heuristic_distractor_score(c, correct_answer, article, question) for c in filtered],
            dtype=np.float32,
        )
    if filtered_bonuses:
        scores = scores + np.asarray(filtered_bonuses, dtype=np.float32)

    ranked = sorted(zip(filtered, scores), key=lambda item: item[1], reverse=True)
    selected: list[str] = []
    selected_sets: list[set[str]] = []

    for candidate, _score in ranked:
        candidate_tokens = set(tokenize(candidate))
        if not candidate_tokens:
            continue
        duplicate = False
        for existing in selected_sets:
            if jaccard_similarity(candidate_tokens, existing) > 0.55:
                duplicate = True
                break
        if duplicate:
            continue
        selected.append(_display_phrase(candidate))
        selected_sets.append(candidate_tokens)
        if len(selected) >= n:
            break

    return _pad_distractors(selected, n)


def _display_phrase(text: str) -> str:
    text = " ".join(str(text).split())
    return text[:1].upper() + text[1:]


def _pad_distractors(selected: list[str], n: int) -> list[str]:
    fallbacks = [
        "Not enough information",
        "A different detail from the passage",
        "None of the listed details",
    ]
    for fallback in fallbacks:
        if len(selected) >= n:
            break
        if fallback not in selected:
            selected.append(fallback)
    return selected[:n]


def _heuristic_hint_scores(sentences: list[str], question: str, correct_answer: str) -> np.ndarray:
    q_content = set(get_content_words(question))
    answer_content = set(get_content_words(correct_answer))
    scores = []
    for sentence in sentences:
        sent_content = set(get_content_words(sentence))
        q_overlap = jaccard_similarity(sent_content, q_content)
        answer_overlap = jaccard_similarity(sent_content, answer_content)
        scores.append(0.65 * q_overlap + 0.35 * answer_overlap)
    return np.asarray(scores, dtype=np.float32)


def get_hints(
    article: str,
    question: str,
    correct_answer: str,
    hint_scorer: Any | None,
    vocab: dict[str, int],
    n_hints: int = 3,
) -> list[str]:
    sentences = split_into_sentences(article)
    if not sentences:
        return ["Read the passage carefully."] * n_hints

    if hint_scorer is not None and vocab:
        features = np.asarray(
            [
                build_hint_sentence_features(sentence, question, article, vocab, idx, len(sentences))
                for idx, sentence in enumerate(sentences)
            ],
            dtype=np.float32,
        )
        scores = _predict_positive_proba(hint_scorer, features)
    else:
        scores = _heuristic_hint_scores(sentences, question, correct_answer)

    ranked = sorted(enumerate(zip(sentences, scores)), key=lambda item: item[1][1], reverse=True)
    selected: list[tuple[int, str, float]] = []
    seen: set[str] = set()

    for idx, (sentence, score) in ranked:
        norm = clean_text(sentence)
        if not norm or norm in seen:
            continue
        if any(abs(idx - existing_idx) <= 1 for existing_idx, _sent, _score in selected) and len(sentences) > 4:
            continue
        selected.append((idx, sentence, float(score)))
        seen.add(norm)
        if len(selected) >= n_hints:
            break

    if len(selected) < n_hints:
        for idx, (sentence, score) in ranked:
            norm = clean_text(sentence)
            if norm in seen:
                continue
            selected.append((idx, sentence, float(score)))
            seen.add(norm)
            if len(selected) >= n_hints:
                break

    selected = selected[:n_hints]
    selected.sort(key=lambda item: item[2])
    hints = [sentence for _idx, sentence, _score in selected]
    while len(hints) < n_hints:
        hints.append("Look for the sentence that best matches the question.")
    return hints[:n_hints]
