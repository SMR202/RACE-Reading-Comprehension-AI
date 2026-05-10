"""Hint tab component."""

from __future__ import annotations

import streamlit as st


def render_hint_panel() -> None:
    st.header("Hint Panel")

    if not st.session_state.get("inference_done"):
        st.info("Submit a passage in Article Input first.")
        return

    st.markdown(f"**Question:** {st.session_state.question}")
    st.divider()

    labels = ["Hint 1: general", "Hint 2: more specific", "Hint 3: near explicit"]
    hints_used = st.session_state.hints_used
    hints = st.session_state.hints
    st.caption(f"{min(hints_used, 3)} of 3 hints revealed")

    for idx, label in enumerate(labels):
        expanded = idx < hints_used
        with st.expander(label, expanded=expanded):
            if expanded:
                st.write(hints[idx] if idx < len(hints) else "No additional hint available.")
            else:
                st.caption("Reveal this hint when you need it.")

    cols = st.columns([1, 1, 2])
    with cols[0]:
        if hints_used < 3 and st.button("Reveal Hint", width="stretch"):
            st.session_state.hints_used += 1
            st.rerun()
    with cols[1]:
        can_reveal_answer = hints_used >= 3 or st.session_state.answer_revealed
        if can_reveal_answer and st.button("Reveal Answer", width="stretch"):
            st.session_state.answer_revealed = True
        elif not can_reveal_answer:
            st.caption("Reveal all hints before showing the answer.")

    if st.session_state.answer_revealed:
        st.success(f"The correct answer is: {st.session_state.correct_answer}")
