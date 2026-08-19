"""Scholarships page."""
import streamlit as st
import config
from components.cards import section_header


def render():
    """Render the scholarships page."""
    section_header(
        "Scholarships & Financial Aid",
        "Merit-based and need-based opportunities at Lebanese universities",
    )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🏆 BAU scholarships", use_container_width=True):
            st.session_state.pending_question = "What scholarships does BAU offer?"
            st.session_state.page = "chat"
            st.rerun()
    with col2:
        if st.button("💰 LAU financial aid", use_container_width=True):
            st.session_state.pending_question = "What financial aid does LAU offer?"
            st.session_state.page = "chat"
            st.rerun()

    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

    section_header("Overview")

    schol_data = [
        ("BAU", "Merit scholarships, ranking awards, Lebanese Baccalaureate scholarship, Jamal Abdul Nasser Award"),
        ("LAU", "Entrance scholarships, honor scholarships, merit scholarships (100% tuition), athletic scholarships, need-based grants"),
        ("LIU", "Need-based financial aid, external scholarship recipients eligible, SAO application required"),
        ("USJ", "Merit scholarship, Magis Grant (regional campuses), athletic scholarship, social grants, interest-free loans"),
        ("BOU", "Limited scholarship information available in indexed sources"),
    ]

    for code, info in schol_data:
        name = config.UNIVERSITY_NAMES.get(code, code)
        st.markdown(
            f'<div class="ug-card" style="margin-bottom:0.75rem">'
            f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:6px">'
            f'<span class="ug-badge ug-badge-violet">{code}</span>'
            f'<span style="font-weight:600">{name}</span>'
            f'</div>'
            f'<div style="font-size:0.85rem;color:var(--text-secondary);line-height:1.5">{info}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
