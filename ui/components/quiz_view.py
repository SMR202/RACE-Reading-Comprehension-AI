"""Quiz tab component."""

from __future__ import annotations

import random
import time

import streamlit as st


def _normalise(text: str) -> str:
    return " ".join(str(text).split()).strip().lower()


def _original_options_available() -> bool:
    options = st.session_state.get("options", {})
    correct = _normalise(st.session_state.get("correct_answer", ""))
    if not all(options.get(label, "").strip() for label in ["A", "B", "C", "D"]):
        return False
    return any(_normalise(value) == correct for value in options.values())


def _build_original_options() -> tuple[dict[str, str], str]:
    options = {label: st.session_state.options[label] for label in ["A", "B", "C", "D"]}
    correct = _normalise(st.session_state.correct_answer)
    correct_label = st.session_state.get("correct_label") or ""
    if correct_label not in options or _normalise(options[correct_label]) != correct:
        correct_label = next(label for label, value in options.items() if _normalise(value) == correct)
    return options, correct_label


def _build_generated_options() -> tuple[dict[str, str], str]:
    correct = st.session_state.correct_answer
    distractors = st.session_state.distractors[:3]
    all_options = [correct] + distractors
    random.Random(st.session_state.option_seed).shuffle(all_options)
    option_labels = {chr(65 + idx): option for idx, option in enumerate(all_options)}
    correct_label = next(label for label, value in option_labels.items() if value == correct)
    return option_labels, correct_label


def render_quiz_view() -> None:
    st.header("Quiz View")

    if not st.session_state.get("inference_done"):
        st.info("Submit a passage in Article Input first.")
        return

    with st.expander("Reading passage", expanded=False):
        st.write(st.session_state.article)

    st.subheader(st.session_state.question)
    st.divider()

    has_original_options = _original_options_available()
    modes = ["Original RACE choices", "AI-generated distractors"] if has_original_options else ["AI-generated distractors"]
    if st.session_state.get("quiz_option_mode") not in modes:
        st.session_state.quiz_option_mode = modes[0]

    previous_mode = st.session_state.get("_last_quiz_option_mode")
    mode = st.radio(
        "Quiz option source",
        options=modes,
        horizontal=True,
        key="quiz_option_mode",
        help="Use original dataset choices for normal quiz behavior, or switch to Model B's generated distractors.",
    )
    if previous_mode is not None and previous_mode != mode:
        st.session_state.check_result = None
        st.session_state.user_answer = None
    st.session_state._last_quiz_option_mode = mode

    if mode == "Original RACE choices" and has_original_options:
        option_labels, correct_label = _build_original_options()
        st.caption("Showing the original RACE answer choices.")
    else:
        option_labels, correct_label = _build_generated_options()
        st.caption("Showing one correct answer plus Model B generated distractors.")

    user_choice = st.radio(
        "Select your answer",
        options=list(option_labels.keys()),
        format_func=lambda key: f"{key}. {option_labels[key]}",
    )

    cols = st.columns([1, 2])
    with cols[0]:
        if st.button("Check Answer", type="primary", width="stretch"):
            is_correct = user_choice == correct_label
            st.session_state.user_answer = user_choice
            st.session_state.check_result = is_correct
            st.session_state.session_log.append(
                {
                    "question": st.session_state.question[:80],
                    "user_answer": user_choice,
                    "correct_answer": correct_label,
                    "is_correct": is_correct,
                    "hints_used": st.session_state.hints_used,
                    "option_source": mode,
                    "model_a_prediction": st.session_state.model_a_pred,
                    "timestamp": time.strftime("%H:%M:%S"),
                }
            )

    if st.session_state.check_result is not None:
        if st.session_state.check_result:
            st.success("Correct.")
        else:
            st.error(f"Incorrect. The correct answer is {correct_label}. {option_labels[correct_label]}")

        if st.session_state.model_a_pred:
            confidence = st.session_state.model_a_conf or 0
            st.info(f"Model A predicted {st.session_state.model_a_pred} with confidence {confidence:.1%}.")
            if st.session_state.get("model_a_scores"):
                with st.expander("Model A option scores", expanded=False):
                    for label, score in st.session_state.model_a_scores.items():
                        st.progress(min(max(float(score), 0.0), 1.0), text=f"{label}: {score:.1%}")
        elif st.session_state.model_a_status:
            st.caption(f"Model A status: {st.session_state.model_a_status}")

    if mode == "AI-generated distractors":
        st.caption("Generated distractors should be reviewed before classroom use.")
