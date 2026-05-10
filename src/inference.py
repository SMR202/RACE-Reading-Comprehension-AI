"""Unified inference API consumed by the Streamlit UI."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import time
from pathlib import Path
from typing import Any

from src.model_a_train import ModelAInference, generate_questions_from_article
from src.model_b_inference import get_distractors, get_hints, load_model_b


ROOT = Path(__file__).resolve().parents[1]
MODEL_A_DIR = ROOT / "models" / "model_a" / "traditional"

_model_b_cache: dict[str, Any] = {}
_model_a_cache: dict[str, Any] = {}
_model_b_lock = Lock()
_model_a_lock = Lock()


def _get_model_b() -> tuple[Any | None, Any | None, dict[str, int]]:
    with _model_b_lock:
        if "vocab" not in _model_b_cache:
            ranker, hint_scorer, vocab = load_model_b()
            _model_b_cache["ranker"] = ranker
            _model_b_cache["hint_scorer"] = hint_scorer
            _model_b_cache["vocab"] = vocab
    return _model_b_cache["ranker"], _model_b_cache["hint_scorer"], _model_b_cache["vocab"]


def _get_model_a() -> ModelAInference:
    with _model_a_lock:
        if "api" not in _model_a_cache:
            required = [
                MODEL_A_DIR / "tfidf_vectorizer.pkl",
                MODEL_A_DIR / "logistic_regression.pkl",
                MODEL_A_DIR / "ohe_vocab.pkl",
            ]
            missing = [path.name for path in required if not path.exists()]
            if missing:
                raise FileNotFoundError(f"missing Model A artifacts: {', '.join(missing)}")
            _model_a_cache["api"] = ModelAInference(MODEL_A_DIR)
    return _model_a_cache["api"]


def verify_options_with_model_a(
    article: str,
    question: str,
    options: dict[str, str],
) -> tuple[str | None, float, dict[str, float]]:
    api = _get_model_a()
    best_label, scores = api.predict_best_answer(article, question, options)
    return best_label, scores[best_label], scores


def generate_questions_with_model_a(article: str, correct_answer: str, n: int = 3) -> tuple[list[dict[str, str]], str]:
    try:
        api = _get_model_a()
        pairs = api.generate_questions(article, correct_answer, n=n)
        status = "available"
    except Exception as exc:
        pairs = generate_questions_from_article(article, correct_answer, n_questions=n)
        status = f"template fallback: {exc}"
    questions = [{"question": q, "answer": a} for q, a in pairs[:n]]
    return questions, status


def run_full_inference(
    article: str,
    question: str,
    correct_answer: str,
    options: dict[str, str] | None = None,
) -> dict[str, Any]:
    options = options or {}

    def run_model_b() -> dict[str, Any]:
        start = time.perf_counter()
        try:
            ranker, hint_scorer, vocab = _get_model_b()
            distractors = get_distractors(article, question, correct_answer, ranker, vocab, n=3)
            hints = get_hints(article, question, correct_answer, hint_scorer, vocab, n_hints=3)
            mode = "trained" if ranker is not None and hint_scorer is not None else "heuristic fallback"
        except Exception as exc:
            vocab = {}
            distractors = get_distractors(article, question, correct_answer, None, vocab, n=3)
            hints = get_hints(article, question, correct_answer, None, vocab, n_hints=3)
            mode = f"heuristic fallback: {exc}"
        return {
            "distractors": distractors,
            "hints": hints,
            "model_b_latency_ms": round((time.perf_counter() - start) * 1000, 1),
            "model_b_mode": mode,
        }

    def run_question_generation() -> dict[str, Any]:
        start = time.perf_counter()
        generated_questions, qg_status = generate_questions_with_model_a(article, correct_answer, n=3)
        return {
            "generated_questions": generated_questions,
            "question_generation_status": qg_status,
            "question_generation_latency_ms": round((time.perf_counter() - start) * 1000, 1),
        }

    def run_model_a_verification() -> dict[str, Any]:
        if not options:
            return {
                "model_a_prediction": None,
                "model_a_confidence": None,
                "model_a_latency_ms": 0.0,
                "model_a_status": "no options provided",
                "model_a_scores": {},
            }
        start_a = time.perf_counter()
        try:
            label, confidence, scores = verify_options_with_model_a(article, question, options)
            return {
                "model_a_prediction": label,
                "model_a_confidence": round(confidence, 4),
                "model_a_status": "available",
                "model_a_scores": {key: round(value, 4) for key, value in scores.items()},
                "model_a_latency_ms": round((time.perf_counter() - start_a) * 1000, 1),
            }
        except Exception as exc:
            return {
                "model_a_prediction": None,
                "model_a_confidence": 0.0,
                "model_a_status": f"unavailable: {exc}",
                "model_a_scores": {},
                "model_a_latency_ms": round((time.perf_counter() - start_a) * 1000, 1),
            }

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [
            pool.submit(run_model_b),
            pool.submit(run_question_generation),
            pool.submit(run_model_a_verification),
        ]
        result: dict[str, Any] = {}
        for future in futures:
            result.update(future.result())

    return result
