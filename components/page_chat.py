"""Chat page — the primary AI interface."""
import streamlit as st
from components.chat import render_chat_history, render_answer


QUICK_CHIPS = [
    "Compare tuition across all 5 universities",
    "What programs does BAU offer?",
    "What scholarships does LAU offer?",
    "How much is 15 credits of BAU Engineering?",
    "Does USJ offer a Master's in AI?",
]


def render(rag):
    """Render the chat page."""
    st.markdown(
        '<div style="margin-bottom:1rem">'
        '<h2 style="font-size:1.4rem;font-weight:700;letter-spacing:-0.02em;margin:0">Ask UniGuide</h2>'
        '<div style="display:flex;align-items:center;gap:8px;margin-top:6px">'
        '<span class="ug-badge ug-badge-online">AI Online</span>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Quick chips (only when chat is empty)
    history = st.session_state.get("history", [])
    if not history:
        st.markdown(
            '<p style="color:var(--text-muted);font-size:0.85rem;margin-bottom:0.5rem">Try asking:</p>',
            unsafe_allow_html=True,
        )
        chip_cols = st.columns(len(QUICK_CHIPS))
        for i, chip in enumerate(QUICK_CHIPS):
            with chip_cols[i]:
                if st.button(chip, key=f"chip_{i}", use_container_width=True):
                    st.session_state.pending_question = chip
                    st.rerun()

    # Chat history
    render_chat_history()

    # Chat input
    question = st.chat_input("Ask anything about Lebanese universities...")

    # Handle pending question from quick actions
    if not question and "pending_question" in st.session_state:
        question = st.session_state.pop("pending_question")

    if question:
        from rag import casual_reply

        # Casual reply
        reply = casual_reply(question)
        if reply is not None:
            result = {
                "answer": reply,
                "sources": [],
                "university": None,
                "hits": [],
            }
            st.session_state.history.append((question, result))
            render_answer(question, result)
        else:
            # RAG
            try:
                with st.spinner("Searching university sources..."):
                    result = rag.answer(question)
                st.session_state.history.append((question, result))
                render_answer(question, result)
            except Exception as exc:
                import config
                provider = config.LLM_PROVIDER
                hint = "Check your GROQ_API_KEY and internet connection." if provider == "groq" else "Make sure Ollama is running."
                st.error(
                    f"**Something went wrong.**\n\n"
                    f"Error: `{exc}`\n\n{hint}"
                )
