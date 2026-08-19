"""Home / Overview page."""
import streamlit as st
import config
from components.cards import hero, section_header, university_card


QUICK_ACTIONS = [
    ("💰", "Compare tuition", "Compare Engineering tuition at BAU, BOU, LAU, LIU and USJ."),
    ("🎓", "Find programs", "What programs does BAU offer at the graduate level?"),
    ("🏆", "Find scholarships", "What scholarships does LAU offer?"),
    ("📝", "Check admissions", "What are the admission requirements for BOU?"),
    ("💲", "Calculate tuition", "How much is 15 credits of BAU undergraduate Engineering?"),
]


def render():
    """Render the home/overview page."""
    hero(
        "Find the right university in Lebanon.",
        "Ask questions, compare programs, explore tuition, and discover "
        "opportunities — all in one place.",
        badge_text="AI UNIVERSITY ASSISTANT",
    )

    # Quick actions
    section_header("Quick Actions")
    cols = st.columns(len(QUICK_ACTIONS))
    for i, (icon, label, prompt) in enumerate(QUICK_ACTIONS):
        with cols[i]:
            if st.button(f"{icon} {label}", key=f"qa_{i}", use_container_width=True):
                st.session_state.pending_question = prompt
                st.session_state.page = "chat"
                st.rerun()

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    # University cards
    section_header(
        "Universities",
        "5 Lebanese universities with verified data",
    )
    cols = st.columns(5)
    for i, code in enumerate(config.UNIVERSITY_NAMES):
        with cols[i]:
            university_card(code)

    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

    # Categories
    section_header("Explore")
    categories = [
        ("💰", "Tuition & Fees", "Compare per-credit costs across universities"),
        ("🎓", "Programs", "Browse undergraduate and graduate programs"),
        ("📝", "Admissions", "Requirements, deadlines, and documents"),
        ("🏆", "Scholarships", "Merit-based and need-based financial aid"),
        ("⚖️", "Compare", "Side-by-side university comparisons"),
    ]
    cols = st.columns(5)
    for i, (icon, title, desc) in enumerate(categories):
        with cols[i]:
            st.markdown(
                f'<div class="ug-card" style="text-align:center;padding:1.5rem 1rem">'
                f'<div style="font-size:1.5rem;margin-bottom:0.5rem">{icon}</div>'
                f'<div style="font-weight:600;font-size:0.9rem;margin-bottom:4px">{title}</div>'
                f'<div style="font-size:0.78rem;color:var(--text-muted)">{desc}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
