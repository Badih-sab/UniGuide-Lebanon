"""Chat interface component."""
import streamlit as st
from components.cards import source_box


def render_sources(sources: list[str]):
    """Render collapsible sources section."""
    if not sources:
        return
    with st.expander("📚 Sources", expanded=False):
        for src in sources:
            source_box(src)


def render_answer(question: str, result: dict):
    """Render a single Q&A exchange."""
    # User message
    with st.chat_message("user"):
        st.markdown(f"**{question}**")

    # Assistant message
    with st.chat_message("assistant"):
        # University badge
        uni = result.get("university")
        if uni:
            import config
            uni_name = config.UNIVERSITY_NAMES.get(uni, uni)
            st.markdown(
                f'<span class="ug-badge ug-badge-accent">{uni_name}</span>',
                unsafe_allow_html=True,
            )

        # Answer text
        answer = result.get("answer", "I couldn't find an answer.")
        st.markdown(answer)

        # Sources
        render_sources(result.get("sources", []))


def render_chat_history():
    """Replay all prior chat messages."""
    history = st.session_state.get("history", [])
    for question, result in history:
        render_answer(question, result)
