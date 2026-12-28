"""RetinaAI – Single-page Streamlit frontend for Retinal Disease Detection."""

from __future__ import annotations

import base64
import io
import os
from typing import Any, Dict, Optional

import requests
import streamlit as st
from PIL import Image, UnidentifiedImageError

from styles import CUSTOM_CSS

BACKEND_URL = os.getenv("RETINAAI_BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="RetinaAI – AI-Powered Retinal Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

EYE_SVG_SMALL = (
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#287C52" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7Z"/>'
    '<circle cx="12" cy="12" r="3"/></svg>'
)
EYE_SVG_HERO = (
    '<svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="#287C52" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7Z"/>'
    '<circle cx="12" cy="12" r="3.2" fill="#E7F3EA"/></svg>'
)


def get_api_health() -> tuple[bool, str]:
    try:
        r = requests.get(f"{BACKEND_URL}/health", timeout=4)
        data = r.json()
        if r.status_code == 200 and data.get("model_loaded"):
            return True, f"● API Connected ({str(data.get('device', 'cpu')).upper()})"
        return False, f"● Model Unavailable: {data.get('error', 'Not loaded')}"
    except (requests.RequestException, ValueError):
        return False, "● API Disconnected"


def post_image(endpoint: str, file_bytes: bytes, name: str, ctype: str) -> Dict[str, Any]:
    resp = requests.post(f"{BACKEND_URL}{endpoint}", files={"file": (name, file_bytes, ctype)}, timeout=60)
    try:
        payload = resp.json()
    except ValueError:
        payload = {"detail": resp.text or f"HTTP {resp.status_code}"}
    if resp.status_code != 200:
        raise RuntimeError(payload.get("detail", f"Request failed ({resp.status_code})"))
    return payload


def img_to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def render_header(api_ready: bool, status_text: str) -> None:
    status_cls = "ra-status-ok" if api_ready else "ra-status-err"
    st.markdown(
        f"""
        <div class="ra-header">
            <div class="ra-brand">
                <div class="ra-logo">{EYE_SVG_SMALL}</div>
                <div>
                    <div class="ra-brand-name">RetinaAI</div>
                    <div class="ra-brand-sub">AI-Powered Retinal Disease Detection</div>
                </div>
            </div>
            <div class="ra-header-right">
                <span class="ra-badge">AI-Powered Analysis</span>
                <span class="ra-status {status_cls}">{status_text}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero() -> None:
    st.markdown(
        f"""
        <div class="ra-hero">
            <div>
                <h1>Advanced Retinal Analysis, Powered by AI</h1>
                <p>
                    Upload a retinal fundus image and use artificial intelligence to identify potential
                    retinal diseases with visual explainability.
                </p>
            </div>
            <div class="ra-hero-icon">{EYE_SVG_HERO}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_results(pred: Dict[str, Any]) -> None:
    predicted = pred["predicted_class"]
    conf_pct = pred["confidence_percent"]
    is_normal = predicted.lower() == "normal"
    chip_cls = "chip-normal" if is_normal else "chip-finding"
    chip_text = "✓ No Disease Detected" if is_normal else "⚠ Potential Finding Detected"

    with st.container(border=True):
        st.markdown('<div class="ra-section-head">Analysis Results</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="ra-section-sub">Model classification output and class confidence distribution.</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="ra-pred-main">
                <div>
                    <div class="ra-pred-label">Predicted Condition</div>
                    <div class="ra-pred-disease">{predicted}</div>
                </div>
                <div class="ra-pred-right">
                    <div class="ra-conf-num">{conf_pct:.2f}%</div>
                    <span class="ra-status-chip {chip_cls}">{chip_text}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        probs: Dict[str, float] = pred["probabilities"]
        bars_html = []
        for cls_name, prob in probs.items():
            pct = prob * 100.0
            is_top = cls_name == predicted
            row_cls = "ra-prob-row is-top" if is_top else "ra-prob-row"
            fill_color = "#287C52" if is_top else "#8CC5A2"
            tag = " (Predicted)" if is_top else ""
            bars_html.append(
                f'<div class="{row_cls}">'
                f'  <div class="ra-prob-meta">'
                f'    <span class="ra-prob-name">{cls_name}{tag}</span>'
                f'    <span class="ra-prob-pct">{pct:.2f}%</span>'
                f"  </div>"
                f'  <div class="ra-prob-track">'
                f'    <div class="ra-prob-fill" style="width: {min(pct, 100.0):.2f}%; background: {fill_color};"></div>'
                f"  </div>"
                f"</div>"
            )
        st.markdown("".join(bars_html), unsafe_allow_html=True)


def render_gradcam(orig_uri: str, exp: Dict[str, Any]) -> None:
    with st.container(border=True):
        st.markdown('<div class="ra-section-head">Understand the AI Prediction</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="ra-section-sub">Visual explanation of the retinal regions influencing the model\'s prediction.</div>',
            unsafe_allow_html=True,
        )
        c1, c2, c3 = st.columns(3, gap="medium")
        cards = [
            (c1, "Original Image", orig_uri),
            (c2, "Grad-CAM Heatmap", f"data:image/png;base64,{exp['heatmap_base64']}"),
            (c3, "Grad-CAM Overlay", f"data:image/png;base64,{exp['overlay_base64']}"),
        ]
        for col, title, src in cards:
            with col:
                st.markdown(
                    f"""
                    <div class="ra-cam-card">
                        <div class="ra-cam-title">{title}</div>
                        <div class="ra-cam-img-wrap">
                            <img src="{src}" alt="{title}" />
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown(
            '<div class="ra-cam-note">Grad-CAM highlights regions that contributed to the model\'s prediction. '
            "Warmer colors represent stronger model activation.</div>",
            unsafe_allow_html=True,
        )


def render_model_info() -> None:
    with st.container(border=True):
        st.markdown('<div class="ra-section-head">About the AI Model</div>', unsafe_allow_html=True)
        items = [
            ("🧬 Model", "EfficientNetB0 + CBAM"),
            ("🩺 Task", "Retinal Disease Classification"),
            ("🔍 Explainability", "Grad-CAM"),
            ("⚡ Backend", "FastAPI"),
            ("🖥️ Frontend", "Streamlit"),
        ]
        cards = "".join(
            f'<div class="ra-info-card"><div class="ra-info-k">{k}</div><div class="ra-info-v">{v}</div></div>'
            for k, v in items
        )
        st.markdown(f'<div class="ra-info-grid">{cards}</div>', unsafe_allow_html=True)


def render_footer() -> None:
    st.markdown(
        """
        <div class="ra-footer">
            <div><strong>RetinaAI – AI-Powered Retinal Disease Detection</strong></div>
            <div>Developed for academic and research purposes.</div>
            <div style="margin-top: 0.45rem;">
                This application is intended for educational and research purposes only. Predictions should not be
                considered a medical diagnosis. Consult a qualified ophthalmologist for medical advice.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    api_ready, status_text = get_api_health()
    render_header(api_ready, status_text)
    render_hero()

    # Section 3: Image Upload
    uploaded_bytes: Optional[bytes] = None
    uploaded_pil: Optional[Image.Image] = None
    file_name, file_type = "image.png", "image/png"

    with st.container(border=True):
        st.markdown('<div class="ra-section-head">Upload Retinal Image</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="ra-section-sub">Drag and drop a retinal fundus photograph (JPG, JPEG, PNG) to begin screening.</div>',
            unsafe_allow_html=True,
        )
        uploaded = st.file_uploader("Upload retinal image", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

        if uploaded is not None:
            uploaded_bytes = uploaded.getvalue()
            file_name = uploaded.name
            file_type = uploaded.type or "image/jpeg"
            try:
                uploaded_pil = Image.open(io.BytesIO(uploaded_bytes)).convert("RGB")
                _, center_col, _ = st.columns([1, 1.2, 1])
                with center_col:
                    st.markdown(f'<div class="ra-file-pill">📄 {file_name}</div>', unsafe_allow_html=True)
                    st.image(uploaded_pil, use_container_width=True)
            except (UnidentifiedImageError, OSError):
                st.error("Invalid or corrupted image file. Please upload a valid JPG, JPEG, or PNG image.")
        else:
            st.info("No image uploaded yet. Select a retinal fundus image above to preview and analyze it.")

        analyze_clicked = st.button("Analyze Retinal Image", type="primary", disabled=(uploaded_pil is None))

    if analyze_clicked and uploaded_bytes and uploaded_pil:
        with st.spinner("Analyzing retinal image and generating Grad-CAM explanation..."):
            try:
                result = post_image("/explain", uploaded_bytes, file_name, file_type)
                st.session_state["result"] = result
                st.session_state["orig_uri"] = img_to_data_uri(uploaded_pil)
                st.session_state["err"] = None
            except requests.ConnectionError:
                st.session_state["err"] = (
                    f"Cannot connect to the FastAPI backend at {BACKEND_URL}. "
                    "Please start it with `uvicorn backend.main:app --reload`."
                )
            except requests.Timeout:
                st.session_state["err"] = "The analysis request timed out. Please try again."
            except Exception as exc:
                st.session_state["err"] = str(exc)

    if st.session_state.get("err"):
        st.error(st.session_state["err"])
    elif "result" in st.session_state:
        render_prediction_results(st.session_state["result"])
        render_gradcam(st.session_state["orig_uri"], st.session_state["result"])

    render_model_info()
    render_footer()


if __name__ == "__main__":
    main()
