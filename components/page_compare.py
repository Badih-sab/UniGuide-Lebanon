"""Compare universities page."""
import streamlit as st
import config
from components.cards import section_header


def render():
    """Render the compare page."""
    section_header(
        "Compare Universities",
        "Side-by-side comparisons of tuition, programs, and admissions",
    )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("⚖️ Compare all tuition", use_container_width=True):
            st.session_state.pending_question = (
                "Compare per-credit Engineering tuition at BAU, BOU, LAU, LIU and USJ"
            )
            st.session_state.page = "chat"
            st.rerun()
    with col2:
        if st.button("🏆 Find cheapest university", use_container_width=True):
            st.session_state.pending_question = (
                "Which is the cheapest university for Engineering in Lebanon?"
            )
            st.session_state.page = "chat"
            st.rerun()

    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

    section_header("Comparison Templates")

    comparisons = [
        ("💰", "BAU vs LIU Engineering tuition", "Compare BAU and LIU Engineering tuition per credit"),
        ("🎓", "BAU vs LAU Computer Science", "What is the difference between BAU and LAU for an undergraduate Computer Science degree tuition?"),
        ("📝", "Admission requirements comparison", "Compare admission requirements at BAU and BOU"),
        ("🏆", "Scholarships comparison", "Compare scholarships at BAU, LAU and USJ"),
    ]

    for icon, label, prompt in comparisons:
        st.markdown(
            f'<div class="ug-quick" style="margin-bottom:0.5rem" onclick="">'
            f'<span class="ug-quick-icon">{icon}</span>'
            f'<span>{label}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        if st.button(f"Ask →", key=f"cmp_{label}", use_container_width=True):
            st.session_state.pending_question = prompt
            st.session_state.page = "chat"
            st.rerun()
