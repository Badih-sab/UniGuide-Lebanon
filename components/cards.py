"""Reusable card and UI components."""
import streamlit as st
import config


def stat_card(value: str, label: str):
    """Render a stat card."""
    st.markdown(
        f'<div class="ug-stat">'
        f'<div class="ug-stat-value">{value}</div>'
        f'<div class="ug-stat-label">{label}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def badge(text: str, variant: str = "accent"):
    """Render an inline badge. Variants: accent, violet, neutral."""
    st.markdown(
        f'<span class="ug-badge ug-badge-{variant}">{text}</span>',
        unsafe_allow_html=True,
    )


def university_card(code: str):
    """Render a university info card."""
    name = config.UNIVERSITY_NAMES.get(code, code)
    categories = ["Tuition", "Programs", "Admissions", "Scholarships"]
    cats_html = " ".join(
        f'<span class="ug-badge ug-badge-neutral" style="font-size:0.7rem">{c}</span>'
        for c in categories
    )
    st.markdown(
        f'<div class="ug-card ug-card-accent" style="cursor:pointer">'
        f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:8px">'
        f'<span class="ug-badge ug-badge-accent">{code}</span>'
        f'<span style="font-weight:600;font-size:0.95rem">{name}</span>'
        f'</div>'
        f'<div style="display:flex;flex-wrap:wrap;gap:4px">{cats_html}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def source_box(source: str):
    """Render a single source item."""
    st.markdown(
        f'<div class="ug-source">'
        f'<span class="ug-source-icon">📄</span>'
        f'<span class="ug-source-label">{source}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


def empty_state(icon: str, title: str, description: str):
    """Render an empty state placeholder."""
    st.markdown(
        f'<div class="ug-empty">'
        f'<div class="ug-empty-icon">{icon}</div>'
        f'<h3>{title}</h3>'
        f'<p>{description}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )


def section_header(title: str, subtitle: str = ""):
    """Render a section header."""
    sub_html = f'<p style="color:var(--text-muted);font-size:0.9rem;margin:0">{subtitle}</p>' if subtitle else ""
    st.markdown(
        f'<div style="margin-bottom:1.5rem">'
        f'<h2 style="font-size:1.4rem;font-weight:700;letter-spacing:-0.02em;margin:0">{title}</h2>'
        f'{sub_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def hero(title: str, subtitle: str, badge_text: str = ""):
    """Render the hero section."""
    badge_html = f'<div class="ug-hero-badge">✦ {badge_text}</div>' if badge_text else ""
    st.markdown(
        f'<div class="ug-hero">'
        f'{badge_html}'
        f'<h1>{title}</h1>'
        f'<p>{subtitle}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )
