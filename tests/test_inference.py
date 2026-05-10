from src.inference import run_full_inference
from src.model_b_inference import get_distractors, get_hints


ARTICLE = (
    "Alice is an English girl. She lives with her grandparents, parents, two brothers and one sister. "
    "Alice has two dogs named Bobby and Tony. Bobby is black and Tony is white. "
    "Alice is a middle school student and likes her dogs very much."
)
QUESTION = "What color is Tony?"
ANSWER = "white"


def test_model_b_fallback_generates_three_distractors_and_hints():
    distractors = get_distractors(ARTICLE, QUESTION, ANSWER, ranker=None, vocab={}, n=3)
    hints = get_hints(ARTICLE, QUESTION, ANSWER, hint_scorer=None, vocab={}, n_hints=3)

    assert len(distractors) == 3
    assert len(hints) == 3
    assert ANSWER.lower() not in {d.lower() for d in distractors}


def test_unified_inference_returns_expected_keys():
    result = run_full_inference(
        article=ARTICLE,
        question=QUESTION,
        correct_answer=ANSWER,
        options={"A": "black", "B": "white", "C": "red", "D": "brown"},
    )

    assert len(result["distractors"]) == 3
    assert len(result["hints"]) == 3
    assert "model_b_latency_ms" in result
    assert "model_a_status" in result
