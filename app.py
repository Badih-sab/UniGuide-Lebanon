"""
UniGuide Lebanon
Modern Streamlit RAG Assistant — 3D University Edition

Run:
    venv\\Scripts\\streamlit run app.py
"""

import streamlit as st

import config
from rag import RAG, casual_reply


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="UniGuide Lebanon",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CUSTOM CSS  (3D UNIVERSITY THEME)
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700;800&family=Inter:wght@400;500;600&display=swap');

    :root {
        --bg0: #f5f7fa;
        --bg1: #eef1f6;
        --glass: rgba(255, 255, 255, 0.7);
        --glass2: rgba(255, 255, 255, 0.5);
        --line: rgba(15, 23, 42, 0.08);
        --tx: #1f2937;
        --mut: #7b8798;
        --b1: #3b82f6;
        --b2: #8b5cf6;
        --cy: #0ea5e9;
        --gr: #10b981;
    }

    * { font-family: 'Inter', system-ui, sans-serif; }

    html, body, [class*="css"] { color: var(--tx); }

    .stApp {
        background:
            radial-gradient(1000px 640px at 88% -12%, rgba(59, 130, 246, 0.08), transparent 62%),
            radial-gradient(900px 600px at -10% 30%, rgba(139, 92, 246, 0.06), transparent 60%),
            radial-gradient(960px 620px at 52% 116%, rgba(14, 165, 233, 0.07), transparent 62%),
            linear-gradient(180deg, #f6f8fa 0%, #eef1f5 46%, #e9edf2 100%);
    }

    .main .block-container {
        max-width: 1180px;
        padding-top: 1.4rem;
        padding-bottom: 9rem;
    }

    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header { background: transparent; }

    ::-webkit-scrollbar { width: 9px; height: 9px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(100, 116, 139, 0.28); border-radius: 8px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(100, 116, 139, 0.45); }

    /* ======================================================
       SIDEBAR
       ====================================================== */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(255, 255, 255, 0.88), rgba(244, 247, 251, 0.94));
        border-right: 1px solid var(--line);
        backdrop-filter: blur(18px);
    }

    section[data-testid="stSidebar"] hr { border-color: var(--line); }

    .sidebar-logo {
        font-size: 26px;
        font-weight: 800;
        color: var(--tx);
        letter-spacing: -0.5px;
        background: linear-gradient(90deg, #2563eb, #7c3aed);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 4px;
    }

    .sidebar-subtitle {
        font-size: 13px;
        color: var(--mut);
        line-height: 1.55;
        margin-bottom: 18px;
    }

    .sidebar-section {
        font-size: 11px;
        font-weight: 700;
        color: #9aa3b2;
        text-transform: uppercase;
        letter-spacing: 1.6px;
        margin-top: 22px;
        margin-bottom: 10px;
    }

    .university-item {
        padding: 8px 11px;
        border-radius: 10px;
        margin-bottom: 5px;
        font-size: 13px;
        color: #374151;
        border: 1px solid transparent;
        transition: all 0.22s ease;
    }

    .university-item:hover {
        background: rgba(59, 130, 246, 0.06);
        border-color: rgba(59, 130, 246, 0.2);
        transform: translateX(3px);
    }

    section[data-testid="stSidebar"] .stButton > button {
        background: #ffffff;
        border: 1px solid var(--line);
        color: #374151;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
    }

    /* ======================================================
       BUTTONS (3D suggestion cards)
       ====================================================== */
    div[data-testid="stButton"] > button {
        border-radius: 18px;
        min-height: 88px;
        background: linear-gradient(160deg, #ffffff, #f2f5f9);
        border: 1px solid var(--line);
        color: #374151;
        font-weight: 600;
        font-size: 15px;
        letter-spacing: 0.2px;
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.06), inset 0 1px 0 #ffffff;
        transition: transform 0.28s cubic-bezier(.2,.7,.3,1.3), box-shadow 0.28s ease, border-color 0.28s ease;
        transform-style: preserve-3d;
        white-space: pre-line;
    }

    div[data-testid="stButton"] > button:hover {
        transform: translateY(-6px) rotateX(3deg) scale(1.015);
        border-color: rgba(59, 130, 246, 0.5);
        box-shadow:
            0 20px 44px rgba(59, 130, 246, 0.16),
            inset 0 1px 0 #ffffff;
        color: #1f2937;
    }

    div[data-testid="stButton"] > button:active {
        transform: translateY(-2px) scale(0.99);
    }

    /* ======================================================
       HERO (above the 3D scene)
       ====================================================== */
    .hero-badge {
        position: relative;
        display: inline-block;
        padding: 8px 18px;
        border-radius: 999px;
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.12), rgba(139, 92, 246, 0.12));
        border: 1px solid rgba(139, 92, 246, 0.3);
        color: #4f46e5;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 2.2px;
        margin-bottom: 16px;
        box-shadow: 0 6px 20px rgba(139, 92, 246, 0.14);
    }

    /* ======================================================
       UNIVERSITY BADGES
       ====================================================== */
    .uni-container {
        display: flex;
        justify-content: center;
        gap: 10px;
        flex-wrap: wrap;
        margin: 6px 0 26px;
    }

    .uni-badge {
        background: linear-gradient(160deg, #ffffff, #f0f3f8);
        border: 1px solid var(--line);
        border-radius: 999px;
        padding: 8px 16px;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.6px;
        color: #4b5563;
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06), inset 0 1px 0 #ffffff;
        transition: all 0.25s ease;
    }

    .uni-badge:hover {
        transform: translateY(-3px) scale(1.05);
        border-color: rgba(14, 165, 233, 0.5);
        color: #1e40af;
        box-shadow: 0 10px 26px rgba(14, 165, 233, 0.16), inset 0 1px 0 #ffffff;
    }

    .suggestion-title {
        text-align: center;
        font-size: 13px;
        font-weight: 700;
        color: var(--mut);
        letter-spacing: 2.4px;
        text-transform: uppercase;
        margin: 16px 0 14px;
    }

    /* ======================================================
       CHAT
       ====================================================== */
    [data-testid="stChatMessage"] {
        border-radius: 20px;
        margin-bottom: 14px;
        padding: 12px 16px;
        background: #ffffff;
        border: 1px solid var(--line);
        box-shadow: 0 8px 26px rgba(15, 23, 42, 0.05);
    }

    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background: linear-gradient(160deg, rgba(59, 130, 246, 0.1), rgba(139, 92, 246, 0.06));
        border-color: rgba(59, 130, 246, 0.22);
    }

    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
        background: #ffffff;
    }

    [data-testid="stChatMessageContent"] {
        line-height: 1.75;
        font-size: 15px;
        color: var(--tx);
    }

    [data-testid="stChatMessageContent"] ul {
        margin: 4px 0;
        padding-left: 22px;
    }

    [data-testid="stChatMessageContent"] li {
        margin-bottom: 3px;
    }

    /* ======================================================
       CHAT INPUT  (minimal pill + metallic send button)
       ====================================================== */
    [data-testid="stChatInput"] {
        background: linear-gradient(180deg, #fafcfe 0%, #eef2f7 100%);
        border: 1px solid #dfe5ee;
        border-radius: 999px;
        padding: 6px 7px;
        box-shadow:
            0 14px 40px rgba(15, 23, 42, 0.1),
            inset 0 0 0 1px rgba(255, 255, 255, 0.6),
            inset 0 2px 10px rgba(15, 23, 42, 0.04);
        transition: box-shadow 0.25s ease, border-color 0.25s ease;
    }

    [data-testid="stChatInput"]:focus-within {
        border-color: rgba(59, 130, 246, 0.45);
        box-shadow:
            0 16px 46px rgba(15, 23, 42, 0.12),
            0 0 0 3px rgba(59, 130, 246, 0.12),
            inset 0 0 0 1px rgba(255, 255, 255, 0.7),
            inset 0 2px 10px rgba(15, 23, 42, 0.04);
    }

    [data-testid="stChatInput"] textarea {
        color: #1f2937 !important;
        caret-color: #1f2937 !important;
        background: transparent !important;
        border-radius: 999px;
        font-size: 15px !important;
    }

    [data-testid="stChatInput"] textarea::placeholder {
        color: #9aa5b4 !important;
        opacity: 1 !important;
    }

    /* Metallic silver circular send button with an up-arrow */
    [data-testid="stChatInput"] button {
        width: 38px !important;
        height: 38px !important;
        flex: 0 0 38px !important;
        border-radius: 50% !important;
        border: 1px solid rgba(148, 163, 184, 0.55) !important;
        background:
            linear-gradient(145deg, #fdfdfe 0%, #e8edf2 30%, #c6cfd9 55%, #dfe5ec 72%, #f2f5f8 100%) !important;
        box-shadow:
            0 3px 10px rgba(15, 23, 42, 0.18),
            inset 0 1px 1px rgba(255, 255, 255, 0.95),
            inset 0 -2px 4px rgba(100, 116, 139, 0.28) !important;
        transition: transform 0.18s ease, box-shadow 0.18s ease;
    }

    [data-testid="stChatInput"] button svg { display: none !important; }

    [data-testid="stChatInput"] button::after {
        content: "↑";
        font-size: 19px;
        font-weight: 800;
        line-height: 1;
        color: #475569;
    }

    [data-testid="stChatInput"] button:hover:not(:disabled) {
        transform: translateY(-1px) scale(1.04);
        box-shadow:
            0 6px 16px rgba(15, 23, 42, 0.24),
            inset 0 1px 1px rgba(255, 255, 255, 0.95),
            inset 0 -2px 4px rgba(100, 116, 139, 0.3) !important;
    }

    [data-testid="stChatInput"] button:disabled {
        opacity: 0.45;
        cursor: default;
    }

    /* ======================================================
       FILTER BADGE  +  SOURCES
       ====================================================== */
    .filter-badge {
        display: inline-block;
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.1), rgba(139, 92, 246, 0.1));
        color: #4f46e5;
        border: 1px solid rgba(59, 130, 246, 0.3);
        border-radius: 999px;
        padding: 5px 12px;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.4px;
        margin-bottom: 9px;
        box-shadow: 0 4px 14px rgba(59, 130, 246, 0.1);
    }

    .source-box {
        background: #f8fafc;
        border: 1px solid var(--line);
        border-radius: 12px;
        padding: 10px 14px;
        margin: 5px 0;
        font-size: 12px;
        color: #64748b;
        word-break: break-word;
    }

    [data-testid="stExpander"] {
        border: 1px solid var(--line);
        border-radius: 16px;
        background: #ffffff;
        overflow: hidden;
    }

    [data-testid="stExpander"] summary {
        color: #64748b;
        font-weight: 600;
    }

    [data-testid="stExpander"] summary:hover { color: var(--tx); }

    /* ======================================================
       MISC WIDGETS
       ====================================================== */
    .stSpinner > div { border-top-color: #7c3aed !important; }

    .app-footer {
        text-align: center;
        color: #8a94a6;
        font-size: 11px;
        letter-spacing: 0.4px;
        margin-top: 50px;
        padding-bottom: 20px;
        line-height: 1.9;
    }

    .app-footer b { color: #64748b; }

    /* ======================================================
       MOBILE
       ====================================================== */
    @media (max-width: 700px) {
        .main .block-container { padding-top: 0.6rem; }
        div[data-testid="stButton"] > button { min-height: 74px; font-size: 14px; }
        .uni-container { gap: 6px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3D UNIVERSITY CAMPUS HERO  (embedded animated scene)
# ============================================================

def campus_hero_html() -> str:
    """An isometric 3D university campus built with CSS transforms, with
    pointer-parallax tilt, floating particles, a starfield and animated aurora."""
    return """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Sora:wght@600;800&family=Inter:wght@400;600&display=swap');
      * { margin: 0; padding: 0; box-sizing: border-box; }
      html, body { height: 100%; overflow: hidden; background: transparent; font-family: 'Inter', sans-serif; }
      #stage { position: relative; width: 100%; height: 100%; perspective: 1500px; overflow: hidden;
               background: linear-gradient(180deg, #e8f0fc 0%, #f4f7fb 52%, #edf1f6 100%); }

      .sky { position: absolute; inset: 0; overflow: hidden; }
      .blob { position: absolute; border-radius: 50%; filter: blur(70px); opacity: .45; will-change: transform; }
      .blob.b1 { width: 460px; height: 460px; left: -80px; top: -120px;
                 background: radial-gradient(circle, rgba(96,165,250,.5), transparent 70%);
                 animation: drift 16s ease-in-out infinite alternate; }
      .blob.b2 { width: 520px; height: 520px; right: -140px; top: -80px;
                 background: radial-gradient(circle, rgba(167,139,250,.42), transparent 70%);
                 animation: drift 20s ease-in-out infinite alternate-reverse; }
      .blob.b3 { width: 420px; height: 420px; left: 34%; bottom: -220px;
                 background: radial-gradient(circle, rgba(56,189,248,.4), transparent 70%);
                 animation: drift 24s ease-in-out infinite alternate; }
      @keyframes drift {
        0%   { transform: translate3d(0,0,0) scale(1); }
        100% { transform: translate3d(60px,-40px,0) scale(1.15); }
      }

      .star { position: absolute; background: #ffffff; border-radius: 50%;
              box-shadow: 0 0 6px rgba(59,130,246,.5); opacity: .55;
              animation: twinkle 3.4s ease-in-out infinite; }
      @keyframes twinkle { 0%,100% { opacity: .2; } 50% { opacity: .9; } }

      .sun {
        position: absolute; right: 12%; top: 7%;
        width: 140px; height: 140px; border-radius: 50%;
        background: radial-gradient(circle at 40% 35%, #fffbe8 0%, #ffe38a 34%, rgba(251, 191, 36, .3) 70%, transparent 72%);
        filter: blur(1px);
        box-shadow: 0 0 70px rgba(251, 191, 36, .35);
        animation: pulse 6s ease-in-out infinite;
      }
      @keyframes pulse { 0%,100% { transform: scale(1); opacity: .9; } 50% { transform: scale(1.08); opacity: 1; } }

      .orbit {
        position: absolute; left: 50%; top: 60%;
        transform-style: preserve-3d;
        animation: spin 46s linear infinite;
      }
      @keyframes spin {
        from { transform: translate(-50%,-50%) rotateX(64deg) rotateZ(-42deg) rotateY(0deg); }
        to   { transform: translate(-50%,-50%) rotateX(64deg) rotateZ(-42deg) rotateY(360deg); }
      }

      .ground {
        position: absolute; left: 50%; top: 50%;
        width: 1150px; height: 1150px;
        transform: translate(-50%,-50%) rotateX(90deg);
        background:
          radial-gradient(circle at 50% 50%, rgba(59,130,246,.16), transparent 55%),
          repeating-linear-gradient(0deg, rgba(15,23,42,.05) 0 1px, transparent 1px 62px),
          repeating-linear-gradient(90deg, rgba(15,23,42,.05) 0 1px, transparent 1px 62px),
          radial-gradient(circle at 50% 50%, #dfe7f1, #cfd9e6);
        box-shadow: 0 0 120px rgba(59,130,246,.18);
      }

      .bld, .tree, .dome, .tower { position: absolute; left: 0; top: 0; transform-style: preserve-3d; }
      .bld .f, .tree .f, .dome .f, .tower .f { position: absolute; left: 0; top: 0; }

      .particle { position: absolute; border-radius: 50%; animation: floaty 8s ease-in-out infinite; }
      @keyframes floaty {
        0%,100% { transform: translateY(0); opacity: .25; }
        50%     { transform: translateY(-46px); opacity: 1; }
      }

      .hero-copy {
        position: absolute; inset: 0 0 auto 0; text-align: center;
        pointer-events: none; z-index: 20; padding: 34px 16px 0;
      }
      .chip {
        display: inline-block; padding: 8px 20px; border-radius: 999px;
        background: linear-gradient(135deg, rgba(59,130,246,.12), rgba(139,92,246,.12));
        border: 1px solid rgba(139,92,246,.3); color: #4f46e5;
        font-size: 10.5px; font-weight: 800; letter-spacing: 2.6px;
        margin-bottom: 18px; box-shadow: 0 8px 26px rgba(139,92,246,.16);
      }
      h1.ht {
        font-family: 'Sora', sans-serif; font-weight: 800;
        font-size: 52px; line-height: 1.08; letter-spacing: -2.4px; color: #1f2937;
        text-shadow: 0 4px 30px rgba(255, 255, 255, 0.95);
        margin-bottom: 18px;
      }
      h1.ht span {
        background: linear-gradient(92deg, #2563eb, #7c3aed, #0ea5e9);
        -webkit-background-clip: text; background-clip: text;
        -webkit-text-fill-color: transparent;
      }
      p.hs { color: #5b6b80; font-size: 16px; line-height: 1.7; max-width: 640px; margin: 0 auto; }

      @media (max-width: 720px) {
        h1.ht { font-size: 34px; letter-spacing: -1.4px; }
        p.hs { font-size: 14px; }
        .orbit { top: 66%; }
      }
    </style>

    <div id="stage">
      <div class="sky">
        <div class="blob b1"></div>
        <div class="blob b2"></div>
        <div class="blob b3"></div>
      </div>
      <div class="sun"></div>

      <div class="hero-copy">
        <div class="chip">✦ AI UNIVERSITY ASSISTANT</div>
        <h1 class="ht">Your universities.<br><span>One intelligent assistant.</span></h1>
        <p class="hs">Tuition &middot; Programs &middot; Admissions &middot; Scholarships<br>across Lebanon&rsquo;s leading universities.</p>
      </div>

      <div class="orbit" id="orbit"></div>
    </div>

    <script>
    (function () {
      var CAMPUS = document.getElementById('orbit');

      function mkFace(w, h, t, bg, extra) {
        var f = document.createElement('div');
        f.className = 'f';
        f.style.width = w + 'px';
        f.style.height = h + 'px';
        f.style.transform = t;
        f.style.background = bg;
        if (extra) f.style.cssText += extra;
        return f;
      }

      function addBox(parent, w, h, d, x, y, z, c, win) {
        var g = document.createElement('div');
        g.className = 'bld';
        g.style.width = w + 'px';
        g.style.height = h + 'px';
        g.style.transform = 'translate3d(' + x + 'px,' + (y - h) + 'px,' + z + 'px)';
        g.style.transformStyle = 'preserve-3d';
        var lite = 'color-mix(in srgb, ' + c + ' 82%, white)';
        var dark = 'color-mix(in srgb, ' + c + ' 58%, black)';
        var darker = 'color-mix(in srgb, ' + c + ' 42%, black)';
        var winBg = '';
        if (win) {
          winBg = 'radial-gradient(circle at ' + win / 2 + 'px ' + win / 2 + 'px, rgba(199,240,255,.95) 1.4px, transparent 2.4px),';
        }
        g.appendChild(mkFace(w, h, 'translateZ(' + d / 2 + 'px)', winBg + 'linear-gradient(180deg, ' + c + ', ' + dark + ')',
          "background-size:" + win + "px " + win + "px, cover; background-position:" + win / 2 + "px " + win / 2 + "px, center; box-shadow: inset 0 -18px 34px rgba(0,0,0,.28);"));
        g.appendChild(mkFace(w, h, 'translateZ(' + (-d / 2) + 'px) rotateY(180deg)', darker));
        g.appendChild(mkFace(d, h, 'translateX(' + w / 2 + 'px) rotateY(90deg)', dark));
        g.appendChild(mkFace(d, h, 'translateX(' + (-w / 2) + 'px) rotateY(-90deg)', darker));
        g.appendChild(mkFace(w, d, 'translateY(' + (-h / 2) + 'px) rotateX(90deg)', lite));
        g.appendChild(mkFace(w, d, 'translateY(' + (h / 2) + 'px) rotateX(-90deg)', darker));
        parent.appendChild(g);
        return g;
      }

      var B = [
        { x: -158, z: -6,  w: 84,  h: 118, d: 84,  c: '#3b82f6', win: 20 },
        { x: -38,  z: 6,   w: 94,  h: 158, d: 94,  c: '#8b5cf6', win: 22 },
        { x: 86,   z: -34, w: 72,  h: 128, d: 72,  c: '#06b6d4', win: 20 },
        { x: -132, z: 104, w: 62,  h: 90,  d: 62,  c: '#10b981', win: 18 },
        { x: -6,   z: 118, w: 68,  h: 96,  d: 68,  c: '#f59e0b', win: 20 },
        { x: 104,  z: 96,  w: 56,  h: 80,  d: 56,  c: '#ef4444', win: 18 },
        { x: 56,   z: 152, w: 50,  h: 72,  d: 50,  c: '#22d3ee', win: 16 },
        { x: -48,  z: 166, w: 54,  h: 66,  d: 54,  c: '#f472b6', win: 16 },
        { x: 168,  z: -8,  w: 44,  h: 56,  d: 44,  c: '#64748b', win: 14 }
      ];
      var i, b;
      for (i = 0; i < B.length; i++) { b = B[i]; addBox(CAMPUS, b.w, b.h, b.d, b.x, 0, b.z, b.c, b.win); }

      // Dome building
      var dome = document.createElement('div');
      dome.className = 'dome';
      dome.style.width = '70px'; dome.style.height = '44px';
      dome.style.transform = 'translate3d(-78px,-44px,190px)';
      dome.style.transformStyle = 'preserve-3d';
      dome.appendChild(mkFace(70, 44, 'translateZ(35px)', 'linear-gradient(180deg,#c084fc,#7c3aed)'));
      dome.appendChild(mkFace(70, 44, 'translateZ(-35px)', '#6d28d9'));
      dome.appendChild(mkFace(70, 44, 'translateX(35px) rotateY(90deg)', '#7c3aed'));
      dome.appendChild(mkFace(70, 44, 'translateX(-35px) rotateY(-90deg)', '#6d28d9'));
      dome.appendChild(mkFace(70, 70, 'translateY(-22px) rotateX(90deg)', '#a78bfa'));
      var sphere = document.createElement('div');
      sphere.style.position = 'absolute'; sphere.style.left = '-6px'; sphere.style.top = '-52px';
      sphere.style.width = '82px'; sphere.style.height = '54px';
      sphere.style.borderRadius = '82px 82px 0 0';
      sphere.style.background = 'radial-gradient(120% 150% at 32% 18%, #c4b5fd 0%, #8b5cf6 46%, #6d28d9 100%)';
      dome.appendChild(sphere);
      CAMPUS.appendChild(dome);

      // Clock tower
      var tower = addBox(CAMPUS, 34, 196, 34, 150, 0, -78, '#475569', 0);
      var clock = document.createElement('div');
      clock.className = 'f';
      clock.style.width = '26px'; clock.style.height = '26px';
      clock.style.left = '-17px'; clock.style.top = '-84px';
      clock.style.transform = 'translateZ(17px) rotateY(180deg)';
      clock.style.borderRadius = '50%';
      clock.style.background = '#f8fafc';
      clock.style.boxShadow = '0 0 18px rgba(59,130,246,.4)';
      var h1 = document.createElement('div');
      h1.style.position = 'absolute'; h1.style.left = '50%'; h1.style.top = '50%';
      h1.style.width = '3px'; h1.style.height = '9px'; h1.style.background = '#334155';
      h1.style.transformOrigin = '50% 100%'; h1.style.transform = 'translate(-50%,-100%) rotate(-40deg)';
      var h2 = document.createElement('div');
      h2.style.position = 'absolute'; h2.style.left = '50%'; h2.style.top = '50%';
      h2.style.width = '2px'; h2.style.height = '7px'; h2.style.background = '#334155';
      h2.style.transformOrigin = '50% 100%'; h2.style.transform = 'translate(-50%,-100%) rotate(120deg)';
      clock.appendChild(h1); clock.appendChild(h2);
      tower.appendChild(clock);

      // Trees
      var TREES = [ { x: -210, z: 60 }, { x: 140, z: 190 }, { x: -150, z: 210 }, { x: 205, z: 40 } ];
      for (i = 0; i < TREES.length; i++) {
        var t = document.createElement('div');
        t.className = 'tree';
        t.style.width = '10px'; t.style.height = '14px';
        t.style.transform = 'translate3d(' + TREES[i].x + 'px,-14px,' + TREES[i].z + 'px)';
        t.style.transformStyle = 'preserve-3d';
        t.appendChild(mkFace(10, 14, 'translateZ(5px)', '#7c4a21'));
        var cn = document.createElement('div');
        cn.style.position = 'absolute'; cn.style.left = '-9px'; cn.style.top = '-18px';
        cn.style.width = '28px'; cn.style.height = '22px'; cn.style.borderRadius = '50% 50% 46% 46%';
        cn.style.background = 'radial-gradient(120% 130% at 34% 24%, #34d399, #059669)';
        cn.style.boxShadow = '0 0 18px rgba(52,211,153,.4)';
        t.appendChild(cn);
        CAMPUS.appendChild(t);
      }

      // Ground
      var g = document.createElement('div');
      g.className = 'ground';
      CAMPUS.appendChild(g);

      // Stars
      var stage = document.getElementById('stage');
      for (i = 0; i < 70; i++) {
        var s = document.createElement('div');
        s.className = 'star';
        var size = 1 + Math.random() * 1.6;
        s.style.width = size + 'px'; s.style.height = size + 'px';
        s.style.left = (Math.random() * 100) + '%';
        s.style.top = (Math.random() * 55) + '%';
        s.style.animationDelay = (Math.random() * 4) + 's';
        stage.appendChild(s);
      }

      // Particles
      var COLORS = ['#2563eb', '#7c3aed', '#0ea5e9', '#f59e0b'];
      for (i = 0; i < 16; i++) {
        var p = document.createElement('div');
        p.className = 'particle';
        var s = 3 + Math.random() * 5;
        p.style.width = s + 'px'; p.style.height = s + 'px';
        p.style.background = COLORS[i % COLORS.length];
        p.style.left = (8 + Math.random() * 84) + '%';
        p.style.top = (30 + Math.random() * 55) + '%';
        p.style.boxShadow = '0 0 12px currentColor';
        p.style.animationDelay = (Math.random() * 7) + 's';
        p.style.animationDuration = (6 + Math.random() * 7) + 's';
        stage.appendChild(p);
      }

      // Pointer parallax tilt
      var tiltWrap = CAMPUS.parentElement; // orbit keeps spin
      var container = document.createElement('div');
      container.style.cssText = 'position:absolute; left:50%; top:60%; width:0; height:0; transform-style:preserve-3d;';
      var tilt = document.createElement('div');
      tilt.style.cssText = 'width:0; height:0; transform-style:preserve-3d;';
      var orbit = document.getElementById('orbit');
      orbit.parentNode.insertBefore(container, orbit);
      container.appendChild(tilt);
      tilt.appendChild(orbit);
      orbit.style.position = 'relative';
      orbit.style.left = 'auto'; orbit.style.top = 'auto';
      orbit.style.animationName = 'spin';
      // fix spin origin: orbit now has no translate in keyframes
      var style = document.createElement('style');
      style.textContent = '@keyframes spin { from { transform: rotateX(64deg) rotateZ(-42deg) rotateY(0deg); } to { transform: rotateX(64deg) rotateZ(-42deg) rotateY(360deg); } }';
      document.head.appendChild(style);

      var tx = 0, ty = 0, cx = 0, cy = 0, cur = 0, target = 0;
      stage.addEventListener('pointermove', function (e) {
        var r = stage.getBoundingClientRect();
        tx = ((e.clientX - r.left) / r.width - 0.5) * 2;
        ty = ((e.clientY - r.top) / r.height - 0.5) * 2;
      });
      (function loop() {
        cx += (tx - cx) * 0.045;
        cy += (ty - cy) * 0.045;
        tilt.style.transform = 'rotateX(' + (-cy * 9) + 'deg) rotateZ(' + (cx * 7) + 'deg)';
        requestAnimationFrame(loop);
      })();
    })();
    </script>
    """


def render_campus_hero():
    st.iframe(campus_hero_html(), width="stretch", height=640)


# ============================================================
# RAG CACHE
# ============================================================

@st.cache_resource
def get_rag() -> RAG:
    return RAG()


# ============================================================
# HELPERS
# ============================================================

def university_name(code):
    return config.UNIVERSITY_NAMES.get(code, code)


def create_result(answer, university=None, sources=None):
    return {
        "answer": answer,
        "sources": sources or [],
        "university": university,
        "hits": [],
    }


def render_sources(sources):
    if not sources:
        return
    with st.expander("📚 View sources"):
        for source in sources:
            st.markdown(
                f"""
                <div class="source-box">
                    📄 {source}
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_answer(question, result):
    # ---------------- USER ----------------
    with st.chat_message("user", avatar="👤"):
        st.markdown(question)

    # ---------------- ASSISTANT ----------------
    with st.chat_message("assistant", avatar="🎓"):
        uni = result.get("university")
        if uni:
            st.markdown(
                f"""
                <div class="filter-badge">
                    🏫 {university_name(uni)}
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown(result.get("answer", "I couldn't find an answer."))
        render_sources(result.get("sources", []))


# ============================================================
# SESSION STATE
# ============================================================

if "history" not in st.session_state:
    st.session_state.history = []


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    provider = config.LLM_PROVIDER.upper()
    st.markdown(
        f"""
        <div class="sidebar-logo">
            🎓 UniGuide
        </div>
        <div class="sidebar-subtitle">
            Your AI assistant for Lebanese
            university information.
        </div>
        <div style="font-size:0.75rem; color:#888; margin-top:4px;">
            LLM: {provider} ({config.CHAT_MODEL})
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown(
        '<div class="sidebar-section">Universities</div>',
        unsafe_allow_html=True,
    )

    for code, name in config.UNIVERSITY_NAMES.items():
        st.markdown(
            f"""
            <div class="university-item">
                <b>{code}</b>
                &nbsp; {name}
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="sidebar-section">Topics</div>',
        unsafe_allow_html=True,
    )

    st.write("💰 Tuition & Fees")
    st.write("🎓 Programs")
    st.write("📝 Admission")
    st.write("🏆 Scholarships")
    st.write("📊 Credits")

    st.divider()

    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.history = []
        st.rerun()

    st.markdown(
        """
        <div style="color:#9aa3b2;font-size:11px;text-align:center;margin-top:15px;">
            Local AI • Ollama • ChromaDB
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# HERO  (3D campus)
# ============================================================

if not st.session_state.history:
    render_campus_hero()

    st.markdown(
        """
        <div style="text-align:center;margin:-6px 0 2px;">
            <span class="hero-badge">✦ AI UNIVERSITY ASSISTANT</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# UNIVERSITY BADGES
# ============================================================

badges = "".join(
    f'<span class="uni-badge">{code}</span>'
    for code in config.UNIVERSITY_NAMES
)

st.markdown(
    f"""
    <div class="uni-container">
        {badges}
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SUGGESTIONS
# ============================================================

if not st.session_state.history:
    st.markdown(
        """
        <div class="suggestion-title">Explore UniGuide</div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("💰  Tuition & Fees", use_container_width=True):
            st.session_state.pending_question = "What is the BAU engineering credit fee?"
            st.rerun()

    with col2:
        if st.button("🎓  Programs", use_container_width=True):
            st.session_state.pending_question = "What undergraduate programs are available at LAU?"
            st.rerun()

    with col3:
        if st.button("🏆  Scholarships", use_container_width=True):
            st.session_state.pending_question = "What scholarships are available at USJ?"
            st.rerun()


# ============================================================
# EXISTING CHAT HISTORY
# ============================================================

for question, result in st.session_state.history:
    render_answer(question, result)


# ============================================================
# CHAT INPUT
# ============================================================

question = st.chat_input("Ask about tuition, programs, admission or scholarships...")


# ============================================================
# HANDLE SUGGESTION BUTTON
# ============================================================

if not question and "pending_question" in st.session_state:
    question = st.session_state.pop("pending_question")


# ============================================================
# PROCESS QUESTION
# ============================================================

if question:
    # --------------------------------------------------------
    # CASUAL QUESTION
    # --------------------------------------------------------
    reply = casual_reply(question)
    if reply is not None:
        result = create_result(reply)
        st.session_state.history.append((question, result))
        render_answer(question, result)

    # --------------------------------------------------------
    # RAG QUESTION
    # --------------------------------------------------------
    else:
        try:
            rag = get_rag()
            with st.spinner("🔎 Searching university documents..."):
                result = rag.answer(question)
            st.session_state.history.append((question, result))
            render_answer(question, result)
        except Exception as exc:
            provider = config.LLM_PROVIDER
            if provider == "groq":
                hint = "Check your GROQ_API_KEY and internet connection."
            else:
                hint = "Make sure Ollama is running."
            st.error(
                f"""
                ⚠️ Something went wrong.

                **Error:**
                `{exc}`

                {hint}
                """
            )


# ============================================================
# FOOTER
# ============================================================

if st.session_state.history:
    st.markdown(
        """
        <div class="app-footer">
            <b>UniGuide Lebanon</b> · AI-powered university information
            <br>
            Answers are based on the indexed university documents.
        </div>
        """,
        unsafe_allow_html=True,
    )
