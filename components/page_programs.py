"""Programs explorer page."""
import streamlit as st
import config
from components.cards import section_header


def render():
    """Render the programs page."""
    section_header(
        "Programs",
        "Browse undergraduate and graduate programs across Lebanese universities",
    )

    # Quick prompts
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🎓 List all BAU programs", use_container_width=True):
            st.session_state.pending_question = "What programs does BAU offer?"
            st.session_state.page = "chat"
            st.rerun()
    with col2:
        if st.button("🔍 Search for a program", use_container_width=True):
            st.session_state.pending_question = "What undergraduate engineering programs does LIU offer?"
            st.session_state.page = "chat"
            st.rerun()

    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

    # University program cards
    section_header("Browse by University")

    programs_info = [
        ("BAU", "Undergraduate & Graduate", "Engineering, Arts, Business, Law, Pharmacy, Sciences"),
        ("BOU", "Undergraduate & Graduate", "Engineering, Sciences, Business, Arts, Medicine"),
        ("LAU", "Undergraduate & Graduate", "Engineering, Arts, Business, Medicine, Pharmacy"),
        ("LIU", "Undergraduate & Graduate", "Engineering, Business, Arts, Pharmacy, Education"),
        ("USJ", "Undergraduate & Graduate", "Engineering, Business, Law, Medicine, Pharmacy"),
    ]

    for code, levels, fields in programs_info:
        name = config.UNIVERSITY_NAMES.get(code, code)
        st.markdown(
            f'<div class="ug-card" style="margin-bottom:0.75rem">'
            f'<div style="display:flex;align-items:center;gap:12px;margin-bottom:6px">'
            f'<span class="ug-badge ug-badge-accent">{code}</span>'
            f'<span style="font-weight:600">{name}</span>'
            f'</div>'
            f'<div style="font-size:0.82rem;color:var(--text-muted)">{levels} — {fields}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    st.info(
        "💡 **Tip:** Ask UniGuide specific questions like "
        "\"Does BAU offer a PhD in Computer Engineering?\" "
        "for instant program existence checks."
    )
