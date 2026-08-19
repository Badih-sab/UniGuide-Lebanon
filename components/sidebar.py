"""Sidebar navigation component."""
import streamlit as st
import config


NAV_ITEMS = [
    {"icon": "🏠", "label": "Overview", "key": "home"},
    {"icon": "💬", "label": "Ask UniGuide", "key": "chat"},
    {"icon": "💰", "label": "Tuition", "key": "tuition"},
    {"icon": "🎓", "label": "Programs", "key": "programs"},
    {"icon": "📝", "label": "Admissions", "key": "admissions"},
    {"icon": "🏆", "label": "Scholarships", "key": "scholarships"},
    {"icon": "⚖️", "label": "Compare", "key": "compare"},
]


def render_sidebar():
    """Render the sidebar navigation and return the selected page key."""
    with st.sidebar:
        # Brand
        st.markdown(
            '<div class="sidebar-brand">'
            '<h2>UniGuide</h2>'
            '<p>Lebanese University AI Assistant</p>'
            '</div>',
            unsafe_allow_html=True,
        )

        # Navigation
        st.markdown('<div class="sidebar-section-label">Navigation</div>',
                     unsafe_allow_html=True)

        page = st.session_state.get("page", "home")

        for item in NAV_ITEMS:
            is_active = page == item["key"]
            active_class = " active" if is_active else ""
            st.markdown(
                f'<div class="sidebar-nav-item{active_class}">'
                f'<span class="nav-icon">{item["icon"]}</span>'
                f'<span class="nav-label">{item["label"]}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
            if st.button(
                item["label"],
                key=f"nav_{item['key']}",
                use_container_width=True,
            ):
                st.session_state.page = item["key"]
                st.rerun()

        # Universities
        st.markdown('<div class="sidebar-section-label">Universities</div>',
                     unsafe_allow_html=True)

        for code, name in config.UNIVERSITY_NAMES.items():
            st.markdown(
                f'<div class="sidebar-uni">'
                f'<span class="uni-code">{code}</span>'
                f'<span>{name}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

        # Divider + footer
        st.markdown('<div class="sidebar-divider"></div>',
                     unsafe_allow_html=True)

        provider = config.LLM_PROVIDER.upper()
        model = config.CHAT_MODEL
        st.markdown(
            f'<div class="sidebar-footer">'
            f'● AI Online — {provider}<br>'
            f'<span style="opacity:0.6">{model}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    return page
