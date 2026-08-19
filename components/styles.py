"""Design system — CSS for UniGuide Lebanon."""

DESIGN_SYSTEM = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg-0: #0a0a0f;
    --bg-1: #111118;
    --bg-2: #1a1a24;
    --bg-3: #22222e;
    --surface: #16161f;
    --surface-hover: #1e1e2a;
    --border: #2a2a38;
    --border-light: #333346;
    --text: #e8e8ef;
    --text-secondary: #9595a8;
    --text-muted: #656578;
    --accent: #00e5a0;
    --accent-dim: #00c98a;
    --accent-glow: rgba(0, 229, 160, 0.12);
    --accent-glow-strong: rgba(0, 229, 160, 0.25);
    --violet: #8b5cf6;
    --violet-dim: rgba(139, 92, 246, 0.15);
    --red: #ef4444;
    --red-dim: rgba(239, 68, 68, 0.12);
    --yellow: #f59e0b;
    --radius: 12px;
    --radius-sm: 8px;
    --radius-lg: 16px;
    --shadow: 0 2px 8px rgba(0,0,0,0.3);
    --shadow-lg: 0 8px 32px rgba(0,0,0,0.4);
    --transition: 0.2s ease;
}

/* ── Global ────────────────────────────────────── */
* { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important; }
.stApp { background: var(--bg-0) !important; color: var(--text) !important; }
.main .block-container { max-width: 960px !important; padding: 2rem 1.5rem !important; }
#MainMenu, footer, header[data-testid="stHeader"] { display: none !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--border-light); }

/* ── Typography ────────────────────────────────── */
h1, h2, h3, h4, h5, h6, p, span, div { color: var(--text) !important; }

/* ── Sidebar ───────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: var(--bg-1) !important;
    border-right: 1px solid var(--border) !important;
}
section[data-testid="stSidebar"] .stMarkdown { padding: 0 !important; }

.sidebar-brand {
    padding: 1.5rem 1rem 1rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 0.5rem;
}
.sidebar-brand h2 {
    font-size: 1.25rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em !important;
    margin: 0 !important;
    background: linear-gradient(135deg, var(--accent), var(--violet));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.sidebar-brand p {
    font-size: 0.75rem !important;
    color: var(--text-muted) !important;
    margin: 4px 0 0 !important;
}

.sidebar-nav-item {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 10px 14px;
    margin: 2px 8px;
    border-radius: var(--radius-sm);
    cursor: pointer;
    transition: all var(--transition);
    font-size: 0.9rem;
    color: var(--text-secondary) !important;
    border: 1px solid transparent;
}
.sidebar-nav-item:hover {
    background: var(--surface-hover);
    color: var(--text) !important;
}
.sidebar-nav-item.active {
    background: var(--accent-glow);
    color: var(--accent) !important;
    border-color: rgba(0, 229, 160, 0.2);
}
.sidebar-nav-item .nav-icon {
    font-size: 1.1rem;
    width: 24px;
    text-align: center;
}
.sidebar-nav-item .nav-label {
    font-weight: 500;
}

.sidebar-section-label {
    font-size: 0.65rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
    color: var(--text-muted) !important;
    padding: 1rem 14px 0.4rem;
}

.sidebar-uni {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 8px 14px;
    margin: 1px 8px;
    border-radius: var(--radius-sm);
    font-size: 0.82rem;
    color: var(--text-secondary) !important;
    transition: all var(--transition);
}
.sidebar-uni:hover { background: var(--surface-hover); color: var(--text) !important; }
.sidebar-uni .uni-code {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    font-weight: 600;
    background: var(--bg-3);
    padding: 2px 6px;
    border-radius: 4px;
    color: var(--accent) !important;
    min-width: 32px;
    text-align: center;
}

.sidebar-divider {
    height: 1px;
    background: var(--border);
    margin: 0.5rem 14px;
}

.sidebar-footer {
    padding: 1rem 14px;
    font-size: 0.7rem;
    color: var(--text-muted) !important;
    border-top: 1px solid var(--border);
}

/* ── Cards ─────────────────────────────────────── */
.ug-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.25rem;
    transition: all var(--transition);
}
.ug-card:hover {
    border-color: var(--border-light);
    box-shadow: var(--shadow);
}
.ug-card-accent {
    border-color: rgba(0, 229, 160, 0.2);
}
.ug-card-accent:hover {
    border-color: var(--accent);
    box-shadow: 0 0 20px var(--accent-glow);
}

/* ── Badges ────────────────────────────────────── */
.ug-badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 4px 10px;
    border-radius: 6px;
    font-size: 0.75rem;
    font-weight: 600;
    font-family: 'JetBrains Mono', monospace;
}
.ug-badge-accent {
    background: var(--accent-glow);
    color: var(--accent);
    border: 1px solid rgba(0, 229, 160, 0.2);
}
.ug-badge-violet {
    background: var(--violet-dim);
    color: var(--violet);
    border: 1px solid rgba(139, 92, 246, 0.2);
}
.ug-badge-neutral {
    background: var(--bg-3);
    color: var(--text-secondary);
    border: 1px solid var(--border);
}
.ug-badge-online {
    background: var(--accent-glow);
    color: var(--accent);
}
.ug-badge-online::before {
    content: '';
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--accent);
    animation: pulse 2s infinite;
}

@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.4; }
}

/* ── Buttons ───────────────────────────────────── */
.stButton > button {
    background: var(--surface) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    font-weight: 500 !important;
    transition: all var(--transition) !important;
}
.stButton > button:hover {
    border-color: var(--accent) !important;
    background: var(--accent-glow) !important;
    color: var(--accent) !important;
}
.stButton > button:focus {
    box-shadow: 0 0 0 2px var(--accent-glow) !important;
}

/* Primary buttons */
.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"] {
    background: var(--accent) !important;
    color: var(--bg-0) !important;
    border: none !important;
    font-weight: 600 !important;
}
.stButton > button[kind="primary"]:hover {
    background: var(--accent-dim) !important;
    box-shadow: 0 0 20px var(--accent-glow-strong) !important;
}

/* ── Chat ──────────────────────────────────────── */
/* Chat input */
.stChatInput {
    border-radius: var(--radius) !important;
}
div[data-testid="stChatInput"] {
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    background: var(--surface) !important;
}
div[data-testid="stChatInput"]:focus-within {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px var(--accent-glow) !important;
}
div[data-testid="stChatInput"] textarea {
    color: var(--text) !important;
    font-size: 0.95rem !important;
}

/* Chat messages */
div[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
    border-radius: var(--radius) !important;
    padding: 1rem 1.25rem !important;
    margin-bottom: 0.5rem !important;
}
div[data-testid="stChatMessage"][data-testid-type="user"] {
    background: var(--bg-2) !important;
    border: 1px solid var(--border) !important;
}
div[data-testid="stChatMessage"][data-testid-type="assistant"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
}

/* Source boxes */
.ug-source {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 8px 12px;
    background: var(--bg-2);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    font-size: 0.8rem;
    color: var(--text-secondary) !important;
    margin-bottom: 4px;
}
.ug-source-icon {
    color: var(--accent);
    font-size: 0.85rem;
}
.ug-source-label {
    font-weight: 500;
    color: var(--text) !important;
}

/* ── Hero ──────────────────────────────────────── */
.ug-hero {
    text-align: center;
    padding: 3rem 0 2rem;
}
.ug-hero h1 {
    font-size: 2.5rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.03em !important;
    line-height: 1.2 !important;
    margin-bottom: 0.75rem !important;
    background: linear-gradient(135deg, var(--text) 0%, var(--text-secondary) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.ug-hero p {
    font-size: 1.1rem !important;
    color: var(--text-secondary) !important;
    max-width: 560px;
    margin: 0 auto 2rem !important;
    line-height: 1.6 !important;
}
.ug-hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 16px;
    border-radius: 20px;
    background: var(--accent-glow);
    border: 1px solid rgba(0, 229, 160, 0.2);
    color: var(--accent);
    font-size: 0.8rem;
    font-weight: 600;
    margin-bottom: 1.5rem;
    letter-spacing: 0.02em;
}

/* ── Grid ──────────────────────────────────────── */
.ug-grid {
    display: grid;
    gap: 1rem;
}
.ug-grid-2 { grid-template-columns: repeat(2, 1fr); }
.ug-grid-3 { grid-template-columns: repeat(3, 1fr); }
.ug-grid-4 { grid-template-columns: repeat(4, 1fr); }

@media (max-width: 768px) {
    .ug-grid-2, .ug-grid-3, .ug-grid-4 { grid-template-columns: 1fr; }
    .ug-hero h1 { font-size: 1.8rem !important; }
    .ug-hero p { font-size: 0.95rem !important; }
    .main .block-container { padding: 1rem !important; }
}

/* ── Stat cards ────────────────────────────────── */
.ug-stat {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.25rem;
    text-align: center;
}
.ug-stat-value {
    font-size: 1.8rem;
    font-weight: 700;
    color: var(--accent) !important;
    font-family: 'JetBrains Mono', monospace;
}
.ug-stat-label {
    font-size: 0.8rem;
    color: var(--text-muted) !important;
    margin-top: 4px;
}

/* ── Quick actions ─────────────────────────────── */
.ug-quick {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 12px 16px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    cursor: pointer;
    transition: all var(--transition);
    color: var(--text-secondary) !important;
    font-size: 0.88rem;
}
.ug-quick:hover {
    border-color: var(--accent);
    background: var(--accent-glow);
    color: var(--accent) !important;
}
.ug-quick-icon { font-size: 1.1rem; }

/* ── Comparison table ──────────────────────────── */
.ug-table {
    width: 100%;
    border-collapse: collapse;
    border: 1px solid var(--border);
    border-radius: var(--radius);
    overflow: hidden;
}
.ug-table th {
    background: var(--bg-2);
    padding: 10px 16px;
    text-align: left;
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--text-secondary) !important;
    border-bottom: 1px solid var(--border);
}
.ug-table td {
    padding: 10px 16px;
    font-size: 0.88rem;
    border-bottom: 1px solid var(--border);
    color: var(--text) !important;
}
.ug-table tr:last-child td { border-bottom: none; }
.ug-table tr:hover td { background: var(--surface-hover); }

/* ── Expander ──────────────────────────────────── */
details[data-testid="stExpander"] {
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    background: var(--surface) !important;
}
details[data-testid="stExpander"] summary {
    color: var(--text-secondary) !important;
    font-size: 0.85rem !important;
}

/* ── Tabs ──────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    background: var(--bg-2) !important;
    border-radius: var(--radius-sm) !important;
    border: 1px solid var(--border) !important;
    gap: 0 !important;
}
.stTabs [data-baseweb="tab"] {
    color: var(--text-secondary) !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    border-radius: var(--radius-sm) !important;
    padding: 8px 16px !important;
}
.stTabs [aria-selected="true"] {
    color: var(--accent) !important;
    background: var(--accent-glow) !important;
}

/* ── Forms ─────────────────────────────────────── */
.stSelectbox > div > div,
.stMultiSelect > div > div {
    background: var(--surface) !important;
    border-color: var(--border) !important;
    color: var(--text) !important;
}
.stSelectbox label, .stMultiSelect label, .stRadio label {
    color: var(--text-secondary) !important;
    font-size: 0.85rem !important;
}

/* ── Spinner ───────────────────────────────────── */
.stSpinner > div {
    border-top-color: var(--accent) !important;
}

/* ── Toast / alerts ────────────────────────────── */
.stAlert {
    border-radius: var(--radius-sm) !important;
    border: 1px solid var(--border) !important;
    background: var(--surface) !important;
}

/* ── Empty state ───────────────────────────────── */
.ug-empty {
    text-align: center;
    padding: 4rem 2rem;
    color: var(--text-muted) !important;
}
.ug-empty-icon { font-size: 3rem; margin-bottom: 1rem; }
.ug-empty h3 { color: var(--text-secondary) !important; font-size: 1.1rem !important; }
.ug-empty p { font-size: 0.9rem !important; }

/* ── Footer ────────────────────────────────────── */
.ug-footer {
    text-align: center;
    padding: 2rem 0 1rem;
    font-size: 0.75rem;
    color: var(--text-muted) !important;
    border-top: 1px solid var(--border);
    margin-top: 2rem;
}
</style>
"""
