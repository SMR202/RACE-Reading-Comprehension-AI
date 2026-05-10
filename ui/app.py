"""Streamlit entry point for the RACE Reading Comprehension AI system."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.inference import run_full_inference
from ui.components.dashboard import render_dashboard
from ui.components.hint_panel import render_hint_panel
from ui.components.quiz_view import render_quiz_view


st.set_page_config(
    page_title="RACE Reading Comprehension AI",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def load_test_split() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "raw" / "test.csv")


def init_state() -> None:
    defaults = {
        "article": "",
        "question": "",
        "correct_answer": "",
        "correct_label": "",
        "options": {},
        "distractors": [],
        "hints": [],
        "hints_used": 0,
        "answer_revealed": False,
        "user_answer": None,
        "check_result": None,
        "inference_done": False,
        "model_a_pred": None,
        "model_a_conf": None,
        "model_a_status": "",
        "model_a_scores": {},
        "model_b_mode": "",
        "generated_questions": [],
        "question_generation_status": "",
        "question_generation_latency": [],
        "session_log": [],
        "model_b_latency": [],
        "model_a_latency": [],
        "option_seed": 42,
        "quiz_option_mode": "Original RACE choices",
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def reset_current_sample() -> None:
    reset_values = {
        "distractors": [],
        "hints": [],
        "hints_used": 0,
        "answer_revealed": False,
        "user_answer": None,
        "check_result": None,
        "inference_done": False,
        "model_a_pred": None,
        "model_a_conf": None,
        "model_a_status": "",
        "model_a_scores": {},
        "model_b_mode": "",
        "generated_questions": [],
        "question_generation_status": "",
    }
    for key, value in reset_values.items():
        st.session_state[key] = value


def load_random_sample() -> None:
    df = load_test_split()
    sample = df.sample(1, random_state=int(time.time()) % 100000).iloc[0]
    answer_key = sample["answer"]
    st.session_state.article = sample["article"]
    st.session_state.question = sample["question"]
    st.session_state.correct_answer = sample[answer_key]
    st.session_state.correct_label = answer_key
    st.session_state.options = {key: sample[key] for key in ["A", "B", "C", "D"]}
    st.session_state.quiz_option_mode = "Original RACE choices"
    st.session_state.option_seed = int(time.time())
    reset_current_sample()


def load_uploaded_text() -> None:
    uploaded = st.session_state.get("uploaded_passage_file")
    if uploaded is None:
        return
    try:
        text = uploaded.read().decode("utf-8")
    except UnicodeDecodeError:
        uploaded.seek(0)
        text = uploaded.read().decode("latin-1", errors="ignore")
    if text.strip():
        st.session_state.article = text.strip()
        reset_current_sample()


def render_article_input() -> None:
    st.header("Article Input")
    st.caption("Paste a passage manually or load one sample from the RACE test split.")

    c1, c2 = st.columns([1, 1])
    with c1:
        if st.button("Load Random RACE Sample", width="stretch"):
            try:
                load_random_sample()
                st.success("Sample loaded.")
            except Exception as exc:
                st.error(f"Could not load sample: {exc}")
    with c2:
        if st.button("Clear Current Sample", width="stretch"):
            st.session_state.article = ""
            st.session_state.question = ""
            st.session_state.correct_answer = ""
            st.session_state.correct_label = ""
            st.session_state.options = {}
            reset_current_sample()

    st.file_uploader(
        "Upload passage text file",
        type=["txt", "md"],
        key="uploaded_passage_file",
        on_change=load_uploaded_text,
    )

    st.session_state.article = st.text_area(
        "Reading Passage",
        value=st.session_state.article,
        height=280,
        placeholder="Paste the reading passage here.",
    )
    st.session_state.question = st.text_input(
        "Question",
        value=st.session_state.question,
        placeholder="Enter the comprehension question.",
    )
    st.session_state.correct_answer = st.text_input(
        "Correct Answer",
        value=st.session_state.correct_answer,
        placeholder="Enter the correct answer text.",
    )

    with st.expander("Optional existing answer choices for Model A verification"):
        cols = st.columns(4)
        labels = ["A", "B", "C", "D"]
        new_options = {}
        for col, label in zip(cols, labels):
            with col:
                new_options[label] = st.text_input(label, value=st.session_state.options.get(label, ""))
        st.session_state.options = {key: value for key, value in new_options.items() if value.strip()}
        matched_labels = [
            key
            for key, value in st.session_state.options.items()
            if value.strip() == st.session_state.correct_answer.strip()
        ]
        if matched_labels:
            st.session_state.correct_label = matched_labels[0]

    st.divider()
    if st.button("Submit and Run Models", type="primary", width="stretch"):
        if not st.session_state.article.strip():
            st.error("Please enter a reading passage.")
            return
        if not st.session_state.question.strip():
            st.error("Please enter a question.")
            return
        if not st.session_state.correct_answer.strip():
            st.error("Please enter the correct answer text.")
            return

        with st.spinner("Running inference..."):
            result = run_full_inference(
                article=st.session_state.article,
                question=st.session_state.question,
                correct_answer=st.session_state.correct_answer,
                options=st.session_state.options,
            )
        st.session_state.distractors = result["distractors"]
        st.session_state.hints = result["hints"]
        st.session_state.model_a_pred = result["model_a_prediction"]
        st.session_state.model_a_conf = result["model_a_confidence"]
        st.session_state.model_a_status = result["model_a_status"]
        st.session_state.model_a_scores = result["model_a_scores"]
        st.session_state.model_b_mode = result["model_b_mode"]
        st.session_state.generated_questions = result["generated_questions"]
        st.session_state.question_generation_status = result["question_generation_status"]
        st.session_state.model_b_latency.append(result["model_b_latency_ms"])
        st.session_state.model_a_latency.append(result["model_a_latency_ms"])
        st.session_state.question_generation_latency.append(result["question_generation_latency_ms"])
        st.session_state.inference_done = True
        st.session_state.hints_used = 0
        st.session_state.answer_revealed = False
        st.session_state.check_result = None
        st.session_state.option_seed = int(time.time())
        st.success(f"Done. Model B latency: {result['model_b_latency_ms']} ms.")

    if st.session_state.inference_done:
        st.divider()
        st.subheader("Model Outputs")
        c1, c2, c3 = st.columns(3)
        c1.metric("Model A", st.session_state.model_a_status or "no options")
        c2.metric("Model B", st.session_state.model_b_mode or "-")
        c3.metric("Generated Distractors", len(st.session_state.distractors))

        if st.session_state.model_a_scores:
            st.markdown("**Model A option scores**")
            score_rows = [
                {"Option": label, "Score": score, "Text": st.session_state.options.get(label, "")}
                for label, score in st.session_state.model_a_scores.items()
            ]
            st.dataframe(score_rows, width="stretch", hide_index=True)

        if st.session_state.generated_questions:
            st.markdown("**Model A generated questions**")
            st.dataframe(st.session_state.generated_questions, width="stretch", hide_index=True)
            st.caption(f"Question generation: {st.session_state.question_generation_status}")


def main() -> None:
    init_state()

    st.sidebar.title("RACE AI System")
    st.sidebar.caption("Intelligent Reading Comprehension Pipeline.")
    st.sidebar.divider()
    st.sidebar.write("Use the tabs to load text, take the quiz, reveal hints, and inspect session analytics.")
    
    st.sidebar.divider()
    st.sidebar.subheader("⚙️ Model Training Controls")
    train_rows = st.sidebar.slider("Training Rows (Models A & B)", min_value=1000, max_value=1000000, value=100000, step=5000)
    vocab_size = st.sidebar.slider("Vocab Size (Both Models)", min_value=1000, max_value=100000, value=10000, step=1000)
    
    if st.sidebar.button("🚀 Retrain Models Locally"):
        progress_text = "Initializing training sequence..."
        progress_bar = st.sidebar.progress(0, text=progress_text)
        import subprocess
        try:
            # Train Model A
            progress_bar.progress(10, text="Training Model A (Classifiers & Verifier)...")
            subprocess.run(["python3", "-m", "src.model_a_train", "--rows", str(train_rows), "--val-rows", "2000", "--ohe-vocab-size", str(vocab_size)], check=True)
            
            # Train Model B
            progress_bar.progress(50, text="Training Model B (Distractor & Hint Engines)...")
            subprocess.run(["python3", "-m", "src.model_b_train", "--distractor-rows", str(train_rows), "--hint-rows", str(train_rows), "--max-vocab", str(vocab_size)], check=True)
            
            # Evaluate
            progress_bar.progress(85, text="Running Validation and Metrics Evaluation...")
            subprocess.run(["python3", "-m", "src.evaluate", "--samples", "200", "--split", "test", "--model", "all"], check=True)
            
            progress_bar.progress(100, text="Training Complete!")
            st.sidebar.success("✅ Models retrained successfully! Re-run inference to see changes.")
            st.rerun() # Refresh to load new metrics
        except Exception as e:
            st.sidebar.error(f"❌ Training failed: {e}")
            progress_bar.empty()

    tabs = st.tabs(["📝 Article Input", "🎯 Quiz View", "💡 Hints", "📊 Analytics"])
    with tabs[0]:
        render_article_input()
    with tabs[1]:
        render_quiz_view()
    with tabs[2]:
        render_hint_panel()
    with tabs[3]:
        render_dashboard()


if __name__ == "__main__":
    main()
