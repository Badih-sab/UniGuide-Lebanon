"""Tuition explorer page."""
import streamlit as st
import config
from components.cards import section_header, empty_state


def render():
    """Render the tuition explorer page."""
    section_header(
        "Tuition & Fees",
        "Explore per-credit costs across Lebanese universities",
    )

    st.info(
        "💡 **Tip:** Ask UniGuide for detailed tuition breakdowns. "
        "Use the chat to get exact figures for specific programs.",
    )

    # Quick comparison prompt
    col1, col2 = st.columns(2)
    with col1:
        if st.button("💰 Compare all universities", use_container_width=True):
            st.session_state.pending_question = (
                "Compare per-credit Engineering tuition at BAU, BOU, LAU, LIU and USJ"
            )
            st.session_state.page = "chat"
            st.rerun()
    with col2:
        if st.button("📊 Cheapest for Engineering", use_container_width=True):
            st.session_state.pending_question = (
                "Which is the cheapest university for Engineering in Lebanon?"
            )
            st.session_state.page = "chat"
            st.rerun()

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    # University tuition overview
    section_header("Quick Reference")

    tuition_data = [
        ("BAU", "Undergraduate", "$228 / credit", "10,988,250 LBP / credit", "2026-2027"),
        ("BAU", "Graduate (Master's)", "$341 / credit", "16,445,000 LBP / credit", "2026-2027"),
        ("BAU", "Graduate (PhD)", "$319 / credit", "15,320,000 LBP / credit", "2026-2027"),
        ("BOU", "Undergraduate", "$535 / credit", "—", "2026-2027"),
        ("BOU", "Graduate", "$545 / credit", "—", "2026-2027"),
        ("LIU", "Undergraduate", "$215 / credit", "—", "2025-2026"),
        ("USJ", "Undergrad (ESIB)", "$188 / credit", "7,209,000 LBP / credit", "2025-2026"),
        ("USJ", "Graduate (ESIB)", "$76 / credit", "2,865,000 LBP / credit", "2025-2026"),
    ]

    # Table header
    st.markdown(
        '<div class="ug-table">'
        '<table style="width:100%;border-collapse:collapse">'
        '<thead><tr>'
        '<th style="background:var(--bg-2);padding:10px 16px;text-align:left;font-size:0.8rem;font-weight:600;color:var(--text-secondary);border-bottom:1px solid var(--border)">University</th>'
        '<th style="background:var(--bg-2);padding:10px 16px;text-align:left;font-size:0.8rem;font-weight:600;color:var(--text-secondary);border-bottom:1px solid var(--border)">Level</th>'
        '<th style="background:var(--bg-2);padding:10px 16px;text-align:left;font-size:0.8rem;font-weight:600;color:var(--text-secondary);border-bottom:1px solid var(--border)">USD</th>'
        '<th style="background:var(--bg-2);padding:10px 16px;text-align:left;font-size:0.8rem;font-weight:600;color:var(--text-secondary);border-bottom:1px solid var(--border)">LBP</th>'
        '<th style="background:var(--bg-2);padding:10px 16px;text-align:left;font-size:0.8rem;font-weight:600;color:var(--text-secondary);border-bottom:1px solid var(--border)">Year</th>'
        '</tr></thead><tbody>',
        unsafe_allow_html=True,
    )

    for uni, level, usd, lbp, year in tuition_data:
        st.markdown(
            f'<tr>'
            f'<td style="padding:10px 16px;border-bottom:1px solid var(--border)"><span class="ug-badge ug-badge-accent">{uni}</span></td>'
            f'<td style="padding:10px 16px;border-bottom:1px solid var(--border);font-size:0.88rem">{level}</td>'
            f'<td style="padding:10px 16px;border-bottom:1px solid var(--border);font-family:JetBrains Mono,monospace;font-weight:600;color:var(--accent)">{usd}</td>'
            f'<td style="padding:10px 16px;border-bottom:1px solid var(--border);font-family:JetBrains Mono,monospace;font-size:0.85rem;color:var(--text-secondary)">{lbp}</td>'
            f'<td style="padding:10px 16px;border-bottom:1px solid var(--border);font-size:0.82rem;color:var(--text-muted)">{year}</td>'
            f'</tr>',
            unsafe_allow_html=True,
        )

    st.markdown('</tbody></table></div>', unsafe_allow_html=True)

    st.markdown(
        '<p style="font-size:0.75rem;color:var(--text-muted);margin-top:0.5rem">'
        '⚠️ Rates shown are reference values. Ask UniGuide for exact program-specific tuition.'
        '</p>',
        unsafe_allow_html=True,
    )
