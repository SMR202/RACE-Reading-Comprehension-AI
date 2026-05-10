"""Analytics dashboard tab component."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


def render_dashboard() -> None:
    st.header("Analytics Dashboard")
    log = st.session_state.session_log
    attempts = len(log)
    correct = sum(1 for row in log if row["is_correct"])
    accuracy = correct / attempts if attempts else 0.0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Attempts", attempts)
    col2.metric("Correct", correct)
    col3.metric("User Accuracy", f"{accuracy:.1%}")
    col4.metric("Hints Used", sum(row.get("hints_used", 0) for row in log))

    st.divider()
    render_model_metrics()
    st.divider()
    st.subheader("Inference Latency")
    b_lats = st.session_state.model_b_latency
    a_lats = [lat for lat in st.session_state.model_a_latency if lat > 0]
    q_lats = st.session_state.get("question_generation_latency", [])

    lat1, lat2, lat3, lat4 = st.columns(4)
    lat1.metric("Model B Average", f"{np.mean(b_lats):.0f} ms" if b_lats else "-")
    lat2.metric("Model A Average", f"{np.mean(a_lats):.0f} ms" if a_lats else "-")
    lat3.metric("Question Gen Avg", f"{np.mean(q_lats):.0f} ms" if q_lats else "-")
    lat4.metric("Model B Mode", st.session_state.get("model_b_mode", "-"))

    if b_lats:
        fig = px.line(
            x=list(range(1, len(b_lats) + 1)),
            y=b_lats,
            labels={"x": "Request", "y": "Latency ms"},
            title="Model B latency over session",
        )
        st.plotly_chart(fig, width="stretch")

    st.divider()
    st.subheader("Session Log")
    if not log:
        st.info("No quiz attempts yet.")
        return

    log_df = pd.DataFrame(log)
    st.dataframe(log_df, width="stretch")
    st.download_button(
        "Export Session Log",
        data=log_df.to_csv(index=False).encode("utf-8"),
        file_name=f"session_log_{time.strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
    )


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def render_model_metrics() -> None:
    root = Path(__file__).resolve().parents[2]
    evaluation = _load_json(root / "report" / "evaluation_metrics.json")
    model_a_training = _load_json(root / "models" / "model_a" / "traditional" / "model_a_metrics.json")

    st.subheader("Saved Model Evaluation")
    if not evaluation and not model_a_training:
        st.info("Run `python3 -m src.evaluate --samples 200 --split test --model all` to populate saved metrics.")
        return

    a_gen = evaluation.get("model_a_generation", {})
    a_verify = evaluation.get("model_a_answer_verification_secondary", {})
    b_gen = evaluation.get("model_b_distractor_generation", {})
    b_secondary = evaluation.get("model_b_distractor_secondary", {})
    h_gen = evaluation.get("model_b_hint_generation", {})
    exact = model_a_training.get("exact_match", {})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model A Q/A BLEU", f"{a_gen.get('top1_mean_bleu', 0):.3f}")
    c2.metric("Model A Q/A ROUGE-L", f"{a_gen.get('top1_mean_rouge_l', 0):.3f}")
    c3.metric("Model A Q/A METEOR", f"{a_gen.get('top1_mean_meteor', 0):.3f}")
    c4.metric("Model B Dist. BLEU", f"{b_gen.get('bleu', 0):.3f}")
    
    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Model B Dist. ROUGE-L", f"{b_gen.get('rouge_l', 0):.3f}")
    c6.metric("Model B Dist. METEOR", f"{b_gen.get('meteor', 0):.3f}")
    c7.metric("Model B Hint BLEU", f"{h_gen.get('near_explicit_bleu', 0):.3f}")
    c8.metric("Model B Hint ROUGE-L", f"{h_gen.get('near_explicit_rouge_l', 0):.3f}")

    st.write("### Internal Classifier Metrics")
    c9, c10, c11, c12 = st.columns(4)
    c9.metric("Model A Verify EM", f"{a_verify.get('exact_match', exact.get('soft_voting_ensemble', 0)):.1%}")
    c10.metric("Model A Verify F1", f"{a_verify.get('binary_macro_f1', 0):.3f}")
    c11.metric("Model B No Answer Leak", f"{b_gen.get('no_answer_leak', b_secondary.get('accuracy_no_answer_leak', 0)):.1%}")
    c12.metric("Model B Diversity", f"{b_secondary.get('pairwise_diversity', 0):.3f}")

    if b_secondary:
        st.caption(
            "Secondary Model B checks: "
            f"token-overlap-F1={b_secondary.get('f1_token_overlap', 0):.3f}, "
            f"diversity={b_secondary.get('pairwise_diversity', 0):.3f}"
        )
