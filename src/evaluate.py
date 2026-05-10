"""Evaluation utilities for Model B."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src.model_a_train import ModelAInference
from src.model_b_inference import get_distractors, get_hints, load_model_b
from src.preprocessing import clean_text, get_content_words, jaccard_similarity, split_into_sentences, tokenize


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
MODEL_A_DIR = ROOT / "models" / "model_a" / "traditional"
REPORT_DIR = ROOT / "report"

_ROUGE = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
_SMOOTH = SmoothingFunction().method1


def _generation_scores(generated: str, references: list[str]) -> dict[str, float]:
    """Return best BLEU/ROUGE-L/METEOR score against one or more references."""
    generated = str(generated or "")
    references = [str(ref or "") for ref in references if str(ref or "").strip()]
    if not generated.strip() or not references:
        return {"bleu": 0.0, "rouge_l": 0.0, "meteor": 0.0}

    gen_tokens = tokenize(generated)
    best = {"bleu": 0.0, "rouge_l": 0.0, "meteor": 0.0}
    for ref in references:
        ref_tokens = tokenize(ref)
        if not ref_tokens or not gen_tokens:
            continue
        bleu = sentence_bleu([ref_tokens], gen_tokens, smoothing_function=_SMOOTH)
        rouge_l = _ROUGE.score(ref, generated)["rougeL"].fmeasure
        meteor = _safe_meteor(ref_tokens, gen_tokens)
        best["bleu"] = max(best["bleu"], float(bleu))
        best["rouge_l"] = max(best["rouge_l"], float(rouge_l))
        best["meteor"] = max(best["meteor"], float(meteor))
    return best


def _safe_meteor(ref_tokens: list[str], gen_tokens: list[str]) -> float:
    try:
        return float(meteor_score([ref_tokens], gen_tokens))
    except LookupError:
        ref_set = set(ref_tokens)
        gen_set = set(gen_tokens)
        matches = len(ref_set & gen_set)
        if matches == 0:
            return 0.0
        precision = matches / max(len(gen_tokens), 1)
        recall = matches / max(len(ref_tokens), 1)
        return (10 * precision * recall) / max(recall + 9 * precision, 1e-9)


def _mean_scores(scores: list[dict[str, float]], prefix: str = "") -> dict[str, float]:
    if not scores:
        return {f"{prefix}bleu": 0.0, f"{prefix}rouge_l": 0.0, f"{prefix}meteor": 0.0}
    return {
        f"{prefix}bleu": float(np.mean([item["bleu"] for item in scores])),
        f"{prefix}rouge_l": float(np.mean([item["rouge_l"] for item in scores])),
        f"{prefix}meteor": float(np.mean([item["meteor"] for item in scores])),
    }


def _gold_hint_sentence(article: str, correct_answer: str) -> str:
    answer_tokens = set(get_content_words(correct_answer))
    sentences = split_into_sentences(article)
    if not sentences:
        return str(correct_answer)
    best_sentence = sentences[0]
    best_overlap = -1.0
    for sentence in sentences:
        overlap = jaccard_similarity(set(get_content_words(sentence)), answer_tokens)
        if overlap > best_overlap:
            best_sentence = sentence
            best_overlap = overlap
    return best_sentence


def evaluate_model_a_answer_verifier(test_df: pd.DataFrame, n_samples: int = 200) -> dict[str, float]:
    """Evaluate Model A both as binary verifier and 4-option answer selector."""
    try:
        model_a = ModelAInference(MODEL_A_DIR)
    except Exception as exc:
        print(f"=== Model A Evaluation Skipped ===\n{exc}")
        return {"available": 0.0}

    sample = test_df.sample(min(n_samples, len(test_df)), random_state=42)
    y_true: list[int] = []
    y_pred: list[int] = []
    exact_matches = 0

    for _, row in sample.iterrows():
        correct_label = row["answer"]
        if correct_label not in {"A", "B", "C", "D"}:
            continue
        options = {key: row[key] for key in ["A", "B", "C", "D"]}
        predicted_label, scores = model_a.predict_best_answer(row["article"], row["question"], options)
        if predicted_label == correct_label:
            exact_matches += 1
        for key in ["A", "B", "C", "D"]:
            y_true.append(1 if key == correct_label else 0)
            y_pred.append(1 if scores[key] >= 0.5 else 0)

    metrics = {
        "available": 1.0,
        "binary_accuracy": float(accuracy_score(y_true, y_pred)) if y_true else 0.0,
        "binary_macro_f1": float(f1_score(y_true, y_pred, average="macro")) if y_true else 0.0,
        "exact_match": exact_matches / max(len(sample), 1),
    }
    print("=== Model A Answer Verification Evaluation ===")
    for key, value in metrics.items():
        if key != "available":
            print(f"{key}: {value:.3f}")
    if y_true:
        print(confusion_matrix(y_true, y_pred))
        print(classification_report(y_true, y_pred, target_names=["Wrong", "Correct"], digits=3))
    return metrics


def evaluate_model_a_generation(test_df: pd.DataFrame, n_samples: int = 200) -> dict[str, object]:
    """Evaluate generated questions/answers against RACE reference Q/A."""
    try:
        model_a = ModelAInference(MODEL_A_DIR)
    except Exception as exc:
        print(f"=== Model A Generation Evaluation Skipped ===\n{exc}")
        return {"available": 0.0}

    sample = test_df.sample(min(n_samples, len(test_df)), random_state=42)
    q_top1: list[dict[str, float]] = []
    a_top1: list[dict[str, float]] = []
    q_best: list[dict[str, float]] = []
    a_best: list[dict[str, float]] = []
    examples: list[dict[str, object]] = []

    for _, row in sample.iterrows():
        correct_label = row["answer"]
        if correct_label not in {"A", "B", "C", "D"}:
            continue
        reference_question = str(row["question"])
        reference_answer = str(row[correct_label])
        generated_pairs = model_a.generate_questions(str(row["article"]), reference_answer, n=3)
        if not generated_pairs:
            continue

        first_q, first_a = generated_pairs[0]
        q_top1.append(_generation_scores(first_q, [reference_question]))
        a_top1.append(_generation_scores(first_a, [reference_answer]))

        q_candidates = [_generation_scores(q, [reference_question]) for q, _a in generated_pairs]
        a_candidates = [_generation_scores(a, [reference_answer]) for _q, a in generated_pairs]
        q_best.append(max(q_candidates, key=lambda item: item["rouge_l"]))
        a_best.append(max(a_candidates, key=lambda item: item["rouge_l"]))

        if len(examples) < 5:
            examples.append(
                {
                    "id": str(row.get("id", "")),
                    "reference_question": reference_question,
                    "reference_answer": reference_answer,
                    "generated": [{"question": q, "answer": a} for q, a in generated_pairs],
                }
            )

    metrics: dict[str, object] = {
        "available": 1.0,
        **_mean_scores(q_top1, "question_top1_"),
        **_mean_scores(a_top1, "answer_top1_"),
        **_mean_scores(q_best, "question_best_of_3_"),
        **_mean_scores(a_best, "answer_best_of_3_"),
        "examples": examples,
    }
    metrics["top1_mean_bleu"] = float(np.mean([metrics["question_top1_bleu"], metrics["answer_top1_bleu"]]))
    metrics["top1_mean_rouge_l"] = float(np.mean([metrics["question_top1_rouge_l"], metrics["answer_top1_rouge_l"]]))
    metrics["top1_mean_meteor"] = float(np.mean([metrics["question_top1_meteor"], metrics["answer_top1_meteor"]]))

    print("=== Model A Generation Evaluation ===")
    for key, value in metrics.items():
        if key not in {"examples", "available"}:
            print(f"{key}: {value:.3f}")
    return metrics


def evaluate_model_b_distractor(test_df: pd.DataFrame, n_samples: int = 200) -> dict[str, float]:
    ranker, _hint_scorer, vocab = load_model_b()
    sample = test_df.sample(min(n_samples, len(test_df)), random_state=42)
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    no_answer_leak = 0
    pairwise_diversities: list[float] = []

    for _, row in sample.iterrows():
        correct_label = row["answer"]
        if correct_label not in {"A", "B", "C", "D"}:
            continue
        article = row["article"]
        question = row["question"]
        correct = row[correct_label]
        gold_wrong = [clean_text(row[k]) for k in ["A", "B", "C", "D"] if k != correct_label]
        generated = get_distractors(article, question, correct, ranker, vocab)
        generated_clean = [clean_text(item) for item in generated]

        if clean_text(correct) not in generated_clean:
            no_answer_leak += 1

        hits = 0
        for distractor in generated_clean:
            d_tokens = set(distractor.split())
            if any(jaccard_similarity(d_tokens, set(gold.split())) > 0.3 for gold in gold_wrong):
                hits += 1
        precision = hits / max(len(generated_clean), 1)
        recall = hits / max(len(gold_wrong), 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

        for i in range(len(generated_clean)):
            for j in range(i + 1, len(generated_clean)):
                sim = jaccard_similarity(set(generated_clean[i].split()), set(generated_clean[j].split()))
                pairwise_diversities.append(1.0 - sim)

    denom = max(len(sample), 1)
    metrics = {
        "accuracy_no_answer_leak": no_answer_leak / denom,
        "precision_token_overlap": float(np.mean(precisions)) if precisions else 0.0,
        "recall_token_overlap": float(np.mean(recalls)) if recalls else 0.0,
        "f1_token_overlap": float(np.mean(f1s)) if f1s else 0.0,
        "pairwise_diversity": float(np.mean(pairwise_diversities)) if pairwise_diversities else 0.0,
    }
    print("=== Model B Distractor Evaluation ===")
    for key, value in metrics.items():
        print(f"{key}: {value:.3f}")
    return metrics


def evaluate_model_b_distractor_generation(test_df: pd.DataFrame, n_samples: int = 200) -> dict[str, object]:
    """Evaluate generated distractors against original RACE wrong options."""
    ranker, _hint_scorer, vocab = load_model_b()
    sample = test_df.sample(min(n_samples, len(test_df)), random_state=42)
    scores: list[dict[str, float]] = []
    no_answer_leak = 0
    examples: list[dict[str, object]] = []

    for _, row in sample.iterrows():
        correct_label = row["answer"]
        if correct_label not in {"A", "B", "C", "D"}:
            continue
        correct = str(row[correct_label])
        gold_wrong = [str(row[k]) for k in ["A", "B", "C", "D"] if k != correct_label]
        generated = get_distractors(str(row["article"]), str(row["question"]), correct, ranker, vocab)
        if clean_text(correct) not in {clean_text(item) for item in generated}:
            no_answer_leak += 1
        for distractor in generated:
            scores.append(_generation_scores(distractor, gold_wrong))
        if len(examples) < 8:
            examples.append(
                {
                    "id": str(row.get("id", "")),
                    "question": str(row["question"]),
                    "correct_answer": correct,
                    "reference_distractors": gold_wrong,
                    "generated_distractors": generated,
                }
            )

    metrics: dict[str, object] = {
        **_mean_scores(scores),
        "no_answer_leak": no_answer_leak / max(len(sample), 1),
        "examples": examples,
    }
    print("=== Model B Distractor Generation Evaluation ===")
    for key, value in metrics.items():
        if key != "examples":
            print(f"{key}: {value:.3f}")
    return metrics


def evaluate_model_b_hints(test_df: pd.DataFrame, n_samples: int = 200) -> dict[str, float]:
    _ranker, hint_scorer, vocab = load_model_b()
    sample = test_df.sample(min(n_samples, len(test_df)), random_state=42)
    precision_at_3: list[float] = []

    for _, row in sample.iterrows():
        correct_label = row["answer"]
        if correct_label not in {"A", "B", "C", "D"}:
            continue
        correct_tokens = set(get_content_words(row[correct_label]))
        hints = get_hints(row["article"], row["question"], row[correct_label], hint_scorer, vocab)
        hits = 0
        for hint in hints:
            hint_tokens = set(get_content_words(hint))
            if jaccard_similarity(hint_tokens, correct_tokens) > 0.15:
                hits += 1
        precision_at_3.append(hits / max(len(hints), 1))

    metrics = {"precision_at_3": float(np.mean(precision_at_3)) if precision_at_3 else 0.0}
    print("=== Model B Hint Evaluation ===")
    for key, value in metrics.items():
        print(f"{key}: {value:.3f}")
    return metrics


def evaluate_model_b_hint_generation(test_df: pd.DataFrame, n_samples: int = 200) -> dict[str, object]:
    """Evaluate hints against the answer-overlapping gold sentence."""
    _ranker, hint_scorer, vocab = load_model_b()
    sample = test_df.sample(min(n_samples, len(test_df)), random_state=42)
    top_hint_scores: list[dict[str, float]] = []
    best_hint_scores: list[dict[str, float]] = []
    examples: list[dict[str, object]] = []

    for _, row in sample.iterrows():
        correct_label = row["answer"]
        if correct_label not in {"A", "B", "C", "D"}:
            continue
        correct = str(row[correct_label])
        gold_sentence = _gold_hint_sentence(str(row["article"]), correct)
        hints = get_hints(str(row["article"]), str(row["question"]), correct, hint_scorer, vocab)
        if hints:
            top_hint_scores.append(_generation_scores(hints[-1], [gold_sentence]))
            best_hint_scores.append(max((_generation_scores(hint, [gold_sentence]) for hint in hints), key=lambda item: item["rouge_l"]))
        if len(examples) < 5:
            examples.append(
                {
                    "id": str(row.get("id", "")),
                    "question": str(row["question"]),
                    "correct_answer": correct,
                    "gold_hint_sentence": gold_sentence,
                    "generated_hints": hints,
                }
            )

    metrics: dict[str, object] = {
        **_mean_scores(top_hint_scores, "near_explicit_"),
        **_mean_scores(best_hint_scores, "best_of_3_"),
        "examples": examples,
    }
    print("=== Model B Hint Generation Evaluation ===")
    for key, value in metrics.items():
        if key != "examples":
            print(f"{key}: {value:.3f}")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Model B.")
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--split", choices=["test", "val"], default="test")
    parser.add_argument("--model", choices=["all", "a", "b"], default="all")
    parser.add_argument("--output-json", default=str(REPORT_DIR / "evaluation_metrics.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(DATA_DIR / f"{args.split}.csv", on_bad_lines="skip").dropna(
        subset=["article", "question", "A", "B", "C", "D", "answer"]
    )
    results: dict[str, object] = {}
    output_path = Path(args.output_json) if args.output_json else None
    if output_path and output_path.exists():
        try:
            results = json.loads(output_path.read_text(encoding="utf-8"))
        except Exception:
            results = {}
    for legacy_key in ["model_a", "model_b_distractor", "model_b_hints"]:
        results.pop(legacy_key, None)
    results.update({"split": args.split, "samples": args.samples})
    if args.model in {"all", "a"}:
        results["model_a_answer_verification_secondary"] = evaluate_model_a_answer_verifier(df, n_samples=args.samples)
        results["model_a_generation"] = evaluate_model_a_generation(df, n_samples=args.samples)
    if args.model in {"all", "b"}:
        results["model_b_distractor_secondary"] = evaluate_model_b_distractor(df, n_samples=args.samples)
        results["model_b_distractor_generation"] = evaluate_model_b_distractor_generation(df, n_samples=args.samples)
        results["model_b_hints_secondary"] = evaluate_model_b_hints(df, n_samples=args.samples)
        results["model_b_hint_generation"] = evaluate_model_b_hint_generation(df, n_samples=args.samples)
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved evaluation metrics to {output_path}")


if __name__ == "__main__":
    main()
