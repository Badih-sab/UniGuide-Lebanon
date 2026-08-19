"""Admissions page."""
import streamlit as st
import config
from components.cards import section_header


def render():
    """Render the admissions page."""
    section_header(
        "Admissions",
        "Requirements, deadlines, and application information",
    )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("📝 BAU admission details", use_container_width=True):
            st.session_state.pending_question = "What are the admission requirements for BAU?"
            st.session_state.page = "chat"
            st.rerun()
    with col2:
        if st.button("📅 Check deadlines", use_container_width=True):
            st.session_state.pending_question = "When is the BAU admission deadline?"
            st.session_state.page = "chat"
            st.rerun()

    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

    section_header("Quick Reference")

    admission_info = [
        ("BAU", "Open admission with merit-based financial aid up to 35%. Documents: transcript, ID, photos."),
        ("BOU", "Competitive admission. Early deadline mid-January. Regular deadline varies by semester."),
        ("LAU", "Application-based with SAT/Baccalaureate scores. Transfer students admitted with equivalency."),
        ("LIU", "Open admission. Application form available at Students' Affairs Office."),
        ("USJ", "Application fee $100. Multiple admission periods per year."),
    ]

    for code, info in admission_info:
        name = config.UNIVERSITY_NAMES.get(code, code)
        st.markdown(
            f'<div class="ug-card" style="margin-bottom:0.75rem">'
            f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:6px">'
            f'<span class="ug-badge ug-badge-accent">{code}</span>'
            f'<span style="font-weight:600">{name}</span>'
            f'</div>'
            f'<div style="font-size:0.85rem;color:var(--text-secondary);line-height:1.5">{info}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
