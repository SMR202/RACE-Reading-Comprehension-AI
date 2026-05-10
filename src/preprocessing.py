"""Shared preprocessing and feature helpers for Model B."""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

import numpy as np


STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "dare", "ought",
    "used", "to", "of", "in", "on", "at", "by", "for", "with", "about",
    "against", "between", "into", "through", "during", "before", "after",
    "above", "below", "from", "up", "down", "out", "off", "over", "under",
    "again", "further", "then", "once", "and", "but", "or", "nor", "so",
    "yet", "both", "either", "neither", "not", "only", "own", "same",
    "than", "too", "very", "just", "because", "as", "until", "while",
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you",
    "your", "yours", "he", "him", "his", "she", "her", "hers", "it", "its",
    "they", "them", "their", "theirs", "this", "that", "these", "those",
    "what", "which", "who", "whom", "when", "where", "why", "how", "all",
    "each", "every", "few", "more", "most", "other", "some", "such", "no",
    "any", "here", "there", "am", "if", "also", "one", "two", "three",
}


def clean_text(text: object) -> str:
    """Lowercase text and keep only alphanumeric tokens."""
    if text is None:
        return ""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: object) -> list[str]:
    return clean_text(text).split()


def remove_stopwords(tokens: Iterable[str]) -> list[str]:
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def get_content_words(text: object) -> list[str]:
    return remove_stopwords(tokenize(text))


def split_into_sentences(text: object) -> list[str]:
    if text is None:
        return []
    raw = str(text).replace("\\n", " ").strip()
    sentences = re.split(r"(?<=[.!?])\s+", raw)
    return [s.strip() for s in sentences if len(s.strip()) > 10]


def jaccard_similarity(tokens_a: Iterable[str], tokens_b: Iterable[str]) -> float:
    set_a, set_b = set(tokens_a), set(tokens_b)
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def extract_candidate_phrases(article: object, min_len: int = 1, max_len: int = 4) -> list[str]:
    """
    Extract phrase candidates from a passage without external NLP dependencies.

    The first pass keeps content-word windows. A second pass adds short original
    sentence spans so multi-word names and noun-like phrases survive cleaning.
    """
    tokens = tokenize(article)
    candidates: set[str] = set()

    for n in range(min_len, max_len + 1):
        for i in range(0, max(len(tokens) - n + 1, 0)):
            gram = tokens[i : i + n]
            content_count = sum(1 for t in gram if t not in STOPWORDS and len(t) > 2)
            if content_count == 0:
                continue
            if n > 1 and content_count / n < 0.4:
                continue
            candidates.add(" ".join(gram))

    for sentence in split_into_sentences(article):
        words = re.findall(r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}", sentence)
        candidates.update(clean_text(w) for w in words if len(w.split()) <= max_len)

    return sorted(c for c in candidates if len(c) > 2)


def build_vocabulary(corpus: Iterable[object], max_vocab: int = 5000) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for text in corpus:
        counter.update(get_content_words(text))
    words = [w for w, _ in counter.most_common(max_vocab)]
    return {word: idx for idx, word in enumerate(words)}


def ohe_encode(text: object, vocab: dict[str, int]) -> np.ndarray:
    vec = np.zeros(len(vocab), dtype=np.float32)
    for token in tokenize(text):
        idx = vocab.get(token)
        if idx is not None:
            vec[idx] = 1.0
    return vec


def cosine_similarity_vectors(v1: np.ndarray, v2: np.ndarray) -> float:
    norm = np.linalg.norm(v1) * np.linalg.norm(v2)
    if norm == 0:
        return 0.0
    return float(np.dot(v1, v2) / norm)


def build_candidate_features(
    candidate: str,
    correct_answer: str,
    article: str,
    question: str,
    vocab: dict[str, int],
) -> np.ndarray:
    cand_vec = ohe_encode(candidate, vocab)
    ans_vec = ohe_encode(correct_answer, vocab)
    art_vec = ohe_encode(str(article)[:1000], vocab)
    q_vec = ohe_encode(question, vocab)

    cand_tokens = tokenize(candidate)
    ans_tokens = tokenize(correct_answer)
    art_tokens = tokenize(article)
    q_tokens = tokenize(question)
    art_counter = Counter(art_tokens)

    cand_set = set(cand_tokens)
    ans_set = set(ans_tokens)
    q_set = set(q_tokens)
    article_len = max(len(art_tokens), 1)
    candidate_lower = clean_text(candidate)
    answer_lower = clean_text(correct_answer)

    freq = sum(art_counter[w] for w in cand_tokens) / article_len
    first_pos = 1.0
    for idx, token in enumerate(art_tokens):
        if token in cand_set:
            first_pos = idx / article_len
            break

    return np.array(
        [
            cosine_similarity_vectors(cand_vec, ans_vec),
            cosine_similarity_vectors(cand_vec, art_vec),
            cosine_similarity_vectors(cand_vec, q_vec),
            jaccard_similarity(candidate_lower, answer_lower),
            jaccard_similarity(cand_set, ans_set),
            freq,
            min(len(cand_tokens) / 10.0, 1.0),
            float(candidate_lower == answer_lower),
            float(candidate_lower in answer_lower or answer_lower in candidate_lower),
            jaccard_similarity(cand_set, q_set),
            first_pos,
        ],
        dtype=np.float32,
    )


def build_hint_sentence_features(
    sentence: str,
    question: str,
    article: str,
    vocab: dict[str, int],
    sentence_index: int,
    total_sentences: int,
) -> np.ndarray:
    sent_vec = ohe_encode(sentence, vocab)
    q_vec = ohe_encode(question, vocab)
    art_vec = ohe_encode(str(article)[:1000], vocab)

    sent_tokens = tokenize(sentence)
    sent_set = set(sent_tokens)
    q_content = set(get_content_words(question))
    answerish_length = min(len(sent_tokens) / 35.0, 1.0)

    q_words_found = sum(1 for w in q_content if w in sent_set)
    q_coverage = q_words_found / max(len(q_content), 1)
    tf_question_words = sum(1 for w in sent_tokens if w in q_content) / max(len(sent_tokens), 1)

    return np.array(
        [
            jaccard_similarity(sent_set, q_content),
            cosine_similarity_vectors(sent_vec, q_vec),
            cosine_similarity_vectors(sent_vec, art_vec),
            sentence_index / max(total_sentences - 1, 1),
            answerish_length,
            q_coverage,
            tf_question_words,
        ],
        dtype=np.float32,
    )
