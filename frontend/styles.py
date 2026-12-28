"""Custom CSS for RetinaAI single-page light-green & white healthcare UI."""

from __future__ import annotations

import base64
from pathlib import Path

_BG_PATH = Path(__file__).resolve().parent / "assets" / "bg.webp"


def _bg_css() -> str:
    if not _BG_PATH.exists():
        return "background-color: #F5FAF6;"
    b64 = base64.b64encode(_BG_PATH.read_bytes()).decode("utf-8")
    return (
        f"background-image: url('data:image/webp;base64,{b64}');"
        "background-size: cover;"
        "background-position: center;"
        "background-attachment: fixed;"
        "background-repeat: no-repeat;"
    )


CUSTOM_CSS = f"""
<style>
:root {{
    --bg-main: #F5FAF6;
    --green-primary: #287C52;
    --green-secondary: #55A875;
    --green-light: #E7F3EA;
    --white: #FFFFFF;
    --text-dark: #20352A;
    --text-muted: #718078;
    --border: #DCE9DF;
}}

.stApp {{
    {_bg_css()}
    color: var(--text-dark);
    font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
}}
.stApp::before {{
    content: "";
    position: fixed;
    inset: 0;
    background: rgba(255, 255, 255, 0.48);
    backdrop-filter: blur(6px);
    -webkit-backdrop-filter: blur(6px);
    pointer-events: none;
    z-index: 0;
}}
[data-testid="stAppViewContainer"] > .main, .block-container {{
    position: relative;
    z-index: 1;
}}

/* Remove top bar and extra Streamlit chrome */
header[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"],
section[data-testid="stSidebar"],
button[data-testid="stExpandSidebarButton"] {{
    display: none !important;
}}
#MainMenu, footer {{ visibility: hidden; }}

.block-container {{
    max-width: 1080px;
    padding-top: 2.25rem;
    padding-bottom: 2.5rem;
}}

/* Section 1: Opaque White Header */
.ra-header {{
    background-color: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1rem 1.5rem;
    margin-bottom: 1.35rem;
    box-shadow: 0 8px 24px rgba(32, 53, 42, 0.10);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 1rem;
}}
.ra-brand {{
    display: flex;
    align-items: center;
    gap: 0.85rem;
}}
.ra-logo {{
    width: 44px;
    height: 44px;
    border-radius: 12px;
    background-color: var(--green-light);
    border: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}}
.ra-brand-name {{
    font-size: 1.35rem;
    font-weight: 750;
    color: var(--text-dark);
    line-height: 1.15;
    margin: 0;
}}
.ra-brand-sub {{
    font-size: 0.84rem;
    color: var(--text-muted);
    margin: 0.1rem 0 0 0;
}}
.ra-header-right {{
    display: flex;
    align-items: center;
    gap: 0.6rem;
    flex-wrap: wrap;
}}
.ra-badge {{
    background-color: var(--green-light);
    color: var(--green-primary);
    border: 1px solid var(--border);
    padding: 0.3rem 0.75rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
}}
.ra-status {{
    padding: 0.3rem 0.8rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
}}
.ra-status-ok {{ background-color: #E7F3EA; color: #287C52; border: 1px solid #BFE0C8; }}
.ra-status-err {{ background-color: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; }}

/* Section 2: Opaque Light-Green Hero */
.ra-hero {{
    background: linear-gradient(135deg, #E7F3EA 0%, #FFFFFF 100%);
    border: 1px solid var(--border);
    border-left: 5px solid var(--green-primary);
    border-radius: 18px;
    padding: 2rem 2.25rem;
    margin-bottom: 1.5rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1.5rem;
    box-shadow: 0 10px 28px rgba(32, 53, 42, 0.10);
}}
.ra-hero h1 {{
    color: var(--text-dark);
    font-size: 1.95rem;
    font-weight: 750;
    line-height: 1.2;
    margin: 0 0 0.65rem 0;
    letter-spacing: -0.02em;
}}
.ra-hero p {{
    color: var(--text-muted);
    font-size: 1rem;
    line-height: 1.6;
    margin: 0;
    max-width: 660px;
}}
.ra-hero-icon {{
    width: 76px;
    height: 76px;
    border-radius: 20px;
    background-color: var(--white);
    border: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    box-shadow: 0 4px 14px rgba(40, 124, 82, 0.10);
}}

/* Opaque White Card Containers */
div[data-testid="stVerticalBlockBorderWrapper"] {{
    background-color: #FFFFFF !important;
    border: 1px solid var(--border) !important;
    border-radius: 16px !important;
    padding: 1rem 1.25rem !important;
    box-shadow: 0 10px 28px rgba(32, 53, 42, 0.10) !important;
    margin-bottom: 1.25rem;
}}

.ra-section-head {{
    color: var(--text-dark);
    font-size: 1.2rem;
    font-weight: 700;
    margin: 0 0 0.25rem 0;
}}
.ra-section-sub {{
    color: var(--text-muted);
    font-size: 0.9rem;
    margin: 0 0 1rem 0;
}}

/* Uploader */
div[data-testid="stFileUploader"] section,
section[data-testid="stFileUploaderDropzone"] {{
    background-color: #E7F3EA !important;
    border: 1.5px dashed #55A875 !important;
    border-radius: 14px !important;
    padding: 1.25rem;
    transition: border-color 0.2s ease, background-color 0.2s ease;
}}
div[data-testid="stFileUploader"] section:hover,
section[data-testid="stFileUploaderDropzone"]:hover {{
    border-color: var(--green-primary) !important;
    background-color: #DCEFE1 !important;
}}
div[data-testid="stFileUploader"] button,
section[data-testid="stFileUploaderDropzone"] button {{
    background-color: #287C52 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    transition: background-color 0.2s ease;
}}
div[data-testid="stFileUploader"] button:hover,
section[data-testid="stFileUploaderDropzone"] button:hover {{
    background-color: #55A875 !important;
    color: #FFFFFF !important;
}}
/* Soft green style for st.info alerts */
div[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) {{
    background-color: #E7F3EA !important;
    color: #20352A !important;
    border: 1px solid #BFE0C8 !important;
    border-left: 4px solid #287C52 !important;
    border-radius: 12px !important;
}}
div[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) svg {{
    fill: #287C52 !important;
    color: #287C52 !important;
}}
.ra-file-pill {{
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background-color: var(--green-light);
    color: var(--green-primary);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 0.3rem 0.85rem;
    font-size: 0.84rem;
    font-weight: 600;
    margin-bottom: 0.75rem;
}}

/* Primary Green Button */
div.stButton > button[kind="primary"] {{
    background-color: var(--green-primary);
    color: var(--white);
    border: none;
    border-radius: 12px;
    padding: 0.72rem 1.5rem;
    font-size: 1rem;
    font-weight: 650;
    width: 100%;
    box-shadow: 0 4px 12px rgba(40, 124, 82, 0.22);
    transition: background-color 0.2s ease, transform 0.15s ease;
}}
div.stButton > button[kind="primary"]:hover {{
    background-color: var(--green-secondary);
    color: var(--white);
    transform: translateY(-1px);
}}
div.stButton > button[kind="primary"]:disabled {{
    background-color: #C7DCD0;
    color: #FFFFFF;
    box-shadow: none;
}}

/* Section 4: Prediction Results */
.ra-pred-main {{
    background-color: var(--green-light);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.25rem 1.4rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 1rem;
    margin-bottom: 1.2rem;
}}
.ra-pred-label {{
    font-size: 0.76rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--green-primary);
    font-weight: 700;
}}
.ra-pred-disease {{
    font-size: 1.65rem;
    font-weight: 750;
    color: var(--text-dark);
    margin: 0.15rem 0 0 0;
}}
.ra-pred-right {{ text-align: right; }}
.ra-conf-num {{
    font-size: 1.65rem;
    font-weight: 750;
    color: var(--green-primary);
    line-height: 1.1;
}}
.ra-status-chip {{
    display: inline-block;
    margin-top: 0.3rem;
    padding: 0.22rem 0.7rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
}}
.chip-normal {{ background-color: #287C52; color: #FFFFFF; }}
.chip-finding {{ background-color: #FFF7ED; color: #B45309; border: 1px solid #FCD34D; }}

/* Horizontal green probability bars */
.ra-prob-row {{ margin-bottom: 0.75rem; }}
.ra-prob-row.is-top .ra-prob-name,
.ra-prob-row.is-top .ra-prob-pct {{
    color: var(--green-primary);
    font-weight: 700;
}}
.ra-prob-meta {{
    display: flex;
    justify-content: space-between;
    font-size: 0.9rem;
    margin-bottom: 0.3rem;
    color: var(--text-dark);
}}
.ra-prob-track {{
    width: 100%;
    height: 11px;
    background-color: #EDF5EF;
    border-radius: 999px;
    overflow: hidden;
    border: 1px solid var(--border);
}}
.ra-prob-fill {{
    height: 100%;
    border-radius: 999px;
    transition: width 0.4s ease;
}}

/* Section 5: Opaque Grad-CAM Cards */
.ra-cam-card {{
    background-color: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 0.85rem;
    text-align: center;
    box-shadow: 0 4px 12px rgba(32, 53, 42, 0.05);
    transition: transform 0.18s ease, box-shadow 0.18s ease;
}}
.ra-cam-card:hover {{
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(40, 124, 82, 0.12);
}}
.ra-cam-title {{
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    color: var(--green-primary);
    margin-bottom: 0.6rem;
    text-transform: uppercase;
}}
.ra-cam-img-wrap {{
    background-color: var(--bg-main);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    aspect-ratio: 1 / 1;
    display: flex;
    align-items: center;
    justify-content: center;
}}
.ra-cam-img-wrap img {{
    width: 100%;
    height: 100%;
    object-fit: contain;
}}
.ra-cam-note {{
    background-color: var(--green-light);
    border: 1px solid var(--border);
    border-left: 4px solid var(--green-primary);
    border-radius: 10px;
    padding: 0.85rem 1.05rem;
    color: var(--text-dark);
    font-size: 0.9rem;
    margin-top: 1rem;
}}

/* Section 6: Opaque Model Info Grid */
.ra-info-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 0.8rem;
    margin-top: 0.5rem;
}}
.ra-info-card {{
    background-color: var(--bg-main);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.85rem 1rem;
    transition: border-color 0.18s ease;
}}
.ra-info-card:hover {{ border-color: var(--green-secondary); }}
.ra-info-k {{
    font-size: 0.76rem;
    color: var(--text-muted);
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.25rem;
}}
.ra-info-v {{
    font-size: 0.96rem;
    color: var(--text-dark);
    font-weight: 700;
}}

/* Section 7: Opaque Footer Card */
.ra-footer {{
    background-color: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 16px;
    text-align: center;
    padding: 1.25rem 1.5rem;
    margin-top: 0.5rem;
    box-shadow: 0 8px 24px rgba(32, 53, 42, 0.08);
    color: var(--text-muted);
    font-size: 0.84rem;
    line-height: 1.6;
}}
.ra-footer strong {{ color: var(--text-dark); }}
</style>
"""
