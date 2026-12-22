"""
Deepfake & AI-Generated Image Detection System - Streamlit Web Application
Uses a single unified Dual-CNN Ensemble combining:
- Native-resolution pretrained ConvNeXt-Tiny CNN (mkk1135/ai-image-detector)
- Local Keras EfficientNetV2B0 CNN (Modern AI + Nano Banana 2.0 + DF40)
"""

import sys
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone
import streamlit as st

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import (
    HF_CNN_MODEL_ID,
    ENSEMBLE_WEIGHT_CONVNEXT,
    ENSEMBLE_WEIGHT_EFFICIENTNET,
    DEFAULT_THRESHOLD,
    MAX_UPLOAD_SIZE_MB,
    PREDICTION_DISCLAIMER,
)
from src.preprocessing import validate_image_file
from src.inference import DeepfakePredictor

# Page Setup
st.set_page_config(
    page_title="Deepfake Image Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# High-Contrast Styling (readable in both Light and Dark Streamlit themes)
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Hero Section */
.hero-card {
    background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
    border: 1px solid #334155;
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 12px 30px -10px rgba(15, 23, 42, 0.45);
}

.hero-title {
    font-size: 2.15rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, #60A5FA 0%, #A78BFA 50%, #F472B6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.5rem;
}

.hero-subtitle {
    font-size: 1.02rem;
    color: #E2E8F0;
    line-height: 1.6;
    max-width: 850px;
}

/* Feature Badges */
.status-pill {
    display: inline-flex;
    align-items: center;
    padding: 0.35rem 0.85rem;
    border-radius: 9999px;
    font-size: 0.8rem;
    font-weight: 700;
    margin-bottom: 0.75rem;
}

.pill-active {
    background: #064E3B;
    color: #6EE7B7;
    border: 1px solid #10B981;
}

.pill-warning {
    background: #78350F;
    color: #FDE68A;
    border: 1px solid #F59E0B;
}

/* Prediction Result Cards - solid dark backgrounds for crisp contrast */
.result-card-real {
    background: linear-gradient(135deg, #064E3B 0%, #065F46 100%);
    border: 2px solid #34D399;
    border-radius: 16px;
    padding: 1.5rem 1.75rem;
    margin: 1rem 0 1.25rem 0;
    box-shadow: 0 8px 24px rgba(16, 185, 129, 0.25);
}

.result-card-fake {
    background: linear-gradient(135deg, #7F1D1D 0%, #991B1B 100%);
    border: 2px solid #F87171;
    border-radius: 16px;
    padding: 1.5rem 1.75rem;
    margin: 1rem 0 1.25rem 0;
    box-shadow: 0 8px 24px rgba(239, 68, 68, 0.28);
}

.result-card-borderline {
    background: linear-gradient(135deg, #78350F 0%, #92400E 100%);
    border: 2px solid #FBBF24;
    border-radius: 16px;
    padding: 1.5rem 1.75rem;
    margin: 1rem 0 1.25rem 0;
    box-shadow: 0 8px 24px rgba(245, 158, 11, 0.25);
}

.prediction-header {
    font-size: 1.7rem;
    font-weight: 800;
    letter-spacing: -0.01em;
    margin-bottom: 0.45rem;
}

.prediction-real-text {
    color: #6EE7B7;
}

.prediction-fake-text {
    color: #FCA5A5;
}

.prediction-borderline-text {
    color: #FDE68A;
}

.prediction-body {
    color: #F8FAFC;
    font-size: 0.96rem;
    line-height: 1.55;
}

/* Metric Display Cards */
.score-card {
    background: #0F172A;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 1.1rem 0.9rem;
    text-align: center;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.18);
}

.score-value {
    font-size: 1.85rem;
    font-weight: 700;
    font-family: 'JetBrains Mono', monospace;
}

.score-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: #CBD5E1;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-top: 0.25rem;
}

/* Decision Margin Bar */
.margin-box {
    background: #1E293B;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 0.65rem 1rem;
    margin: 0.9rem 0;
    font-size: 0.88rem;
    color: #F1F5F9;
}

/* Info Box */
.info-glass {
    background: #1E293B;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 1.15rem 1.25rem;
    margin: 0.5rem 0 1rem 0;
    font-size: 0.93rem;
    line-height: 1.55;
    color: #F1F5F9;
}

.info-glass strong {
    color: #93C5FD;
}

/* Disclaimer Box */
.disclaimer-box {
    background: #1E293B;
    border-left: 4px solid #F59E0B;
    border-radius: 0 10px 10px 0;
    padding: 0.95rem 1.2rem;
    margin-top: 1.25rem;
    font-size: 0.86rem;
    color: #F8FAFC;
    line-height: 1.55;
}

.disclaimer-box strong {
    color: #FCD34D;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

@st.cache_resource
def load_predictor():
    """Caches the unified Dual-CNN Ensemble DeepfakePredictor."""
    return DeepfakePredictor(backend="ensemble")


def render_sidebar():
    """Renders the sidebar with unified Dual-CNN status and threshold slider."""
    st.sidebar.markdown("## 🛡️ Model Configuration")

    with st.sidebar:
        with st.spinner("Loading Dual-CNN Ensemble..."):
            predictor = load_predictor()

    backend_key = "ensemble"

    # Decision Threshold Control
    threshold = st.sidebar.slider(
        "Decision Threshold (AI / Fake Score)",
        min_value=0.10,
        max_value=0.90,
        value=float(st.session_state.get("global_threshold", DEFAULT_THRESHOLD)),
        step=0.05,
        key="global_threshold",
        help="If the merged Dual-CNN AI/fake score meets or exceeds this threshold, the system flags the image as LIKELY DEEPFAKE.",
    )

    if st.sidebar.button("🔄 Reload Model Weights", use_container_width=True):
        st.cache_resource.clear()
        st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Unified Dual-CNN Architecture")

    if predictor.is_ready:
        st.sidebar.markdown(
            f'<div class="status-pill pill-active">● Active: Dual-CNN Ensemble</div>',
            unsafe_allow_html=True,
        )
    else:
        st.sidebar.markdown(
            '<div class="status-pill pill-warning">⚠ Model Unavailable</div>',
            unsafe_allow_html=True,
        )
        if predictor.load_error:
            st.sidebar.caption(predictor.load_error)

    st.sidebar.markdown(
        f"""
        - **Model 1 ({int(ENSEMBLE_WEIGHT_CONVNEXT*100)}%):** `{HF_CNN_MODEL_ID}` *(ConvNeXt-Tiny, native res up to 2048px)*
        - **Model 2 ({int(ENSEMBLE_WEIGHT_EFFICIENTNET*100)}%):** `best_model.keras` *(EfficientNetV2B0, Nano Banana 2.0 + Modern AI + DF40)*
        - **Merging:** Weighted average of both CNN probabilities
        - **Transparency:** Shows both individual CNN scores + agreement status
        """
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Verification Protocol")
    st.sidebar.caption(
        "Both CNN models evaluate every image independently and their probabilities are merged "
        "into one final AI / Fake Score and Real Score."
    )
    return predictor, backend_key, float(threshold)


def render_home_page(backend_key: str):
    """Renders the top overview section explaining detection mechanics."""
    engine_label = "Unified Dual-CNN Ensemble (ConvNeXt-Tiny + EfficientNetV2B0)"
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="status-pill pill-active">{engine_label}</div>
            <div class="hero-title">Deepfake Image Detection System</div>
            <div class="hero-subtitle">
                Inspect digital photographs and AI-generated imagery for algorithmic synthesis,
                diffusion artifacts, and manipulation using deep vision models.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            """
            <div class="info-glass">
                <strong>1. Visual Feature Extraction</strong><br>
                Analyzes global scene semantics, lighting coherence, lens characteristics, and fine pixel textures.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="info-glass">
                <strong>2. Synthesis Artifact Check</strong><br>
                Flags hallmarks of generative AI (diffusion smoothing, unnatural bokeh, texture repetition, and warping).
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            """
            <div class="info-glass">
                <strong>3. Honest Probability Scoring</strong><br>
                Outputs dual-class softmax/sigmoid probabilities directly against your configured decision threshold.
            </div>
            """,
            unsafe_allow_html=True,
        )


def generate_report_text(result: dict, filename: str) -> str:
    """Creates a downloadable formatted text report."""
    breakdown_lines = []
    for m_label, m_info in (result.get("model_breakdown") or {}).items():
        breakdown_lines.append(
            f"  - {m_label}: {m_info['verdict']} (AI {m_info['fake_score_percent']}%, Real {m_info['real_score_percent']}%)"
        )
    breakdown_block = "\n".join(breakdown_lines) if breakdown_lines else "  (Single model mode)"
    return f"""=======================================================
DEEPFAKE IMAGE DETECTION AUDIT REPORT
=======================================================
Timestamp:             {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}
Analyzed Filename:     {filename}
Final Prediction:      {result['prediction']}
Dominant Category:     {result['dominant_class'].upper()}
-------------------------------------------------------
CONFIDENCE SCORES
-------------------------------------------------------
AI / Fake Score:       {result['fake_score']:.4f} ({result['fake_score_percent']}%)
Real Class Score:      {result['real_score']:.4f} ({result['real_score_percent']}%)
Decision Threshold:    {result['threshold']:.2f} ({result['threshold_percent']}%)
Overall Confidence:    {result['confidence_percent']}%
Borderline (35-65%):   {result.get('is_borderline', False)}
Models Agree:          {result.get('models_agree', 'N/A')}
-------------------------------------------------------
SUB-MODEL BREAKDOWN
-------------------------------------------------------
{breakdown_block}
-------------------------------------------------------
TECHNICAL DETAILS
-------------------------------------------------------
Input Resolution:      {result.get('metadata', {}).get('original_width', 'N/A')}x{result.get('metadata', {}).get('original_height', 'N/A')} px
Detection Backend:     {result.get('backend', 'N/A')}
Model Name:            {result.get('model_name', 'N/A')}
Model Reference:       {result.get('model_path', 'N/A')}
Explanation:
{result['explanation']}
-------------------------------------------------------
DISCLAIMER:
{result['disclaimer']}
======================================================="""


def main():
    predictor, backend_key, selected_threshold = render_sidebar()
    render_home_page(backend_key)

    st.markdown("### Image Analysis")
    st.write("Upload a photograph or AI-generated image to evaluate its authenticity. Supported formats: JPG, JPEG, PNG.")

    with st.expander("⚙️ Decision Sensitivity & Detection Protocol", expanded=False):
        st.write(
            f"The model computes an **AI / Fake Score** in [0%, 100%] and a complementary **Real Score** (`100% - Fake Score`). "
            f"If the AI / Fake Score meets or exceeds the active decision threshold of **{selected_threshold * 100:.1f}%**, "
            f"the image is classified as **LIKELY DEEPFAKE**.\n\n"
            f"You can adjust the decision threshold or switch detection engines in the left sidebar."
        )

    uploaded_file = st.file_uploader(
        "Choose an image file...",
        type=["jpg", "jpeg", "png"],
        help=f"Maximum file size allowed: {MAX_UPLOAD_SIZE_MB} MB",
    )

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        is_valid, val_msg, pil_img = validate_image_file(file_bytes)

        if not is_valid:
            st.error(f"⚠️ Validation Failed: {val_msg}")
            return

        file_hash = hashlib.md5(file_bytes).hexdigest()
        cache_key = f"{file_hash}:{backend_key}:{selected_threshold:.2f}"

        col_img, col_metrics = st.columns([1, 1], gap="large")

        with col_img:
            st.markdown("##### Uploaded Image Preview")
            st.image(
                pil_img,
                width="stretch",
                caption=f"{uploaded_file.name} ({pil_img.width}×{pil_img.height} px)",
            )
            st.caption(f"File Size: {len(file_bytes) / 1024:.1f} KB | Mode: {pil_img.mode}")

        with col_metrics:
            st.markdown("##### Forensic Analysis")

            if not predictor.is_ready:
                st.error(
                    f"⚠️ Detection model is unavailable.\n\n{predictor.load_error or 'Please check model configuration.'}"
                )
                return

            analyze_btn = st.button("🔍 Analyze Image", type="primary", use_container_width=True)

            if analyze_btn:
                with st.spinner(f"Running {predictor.model_display_name} inference..."):
                    result = predictor.predict(pil_img, threshold=selected_threshold)
                st.session_state["last_result_key"] = cache_key
                st.session_state["last_result"] = result

            result = (
                st.session_state.get("last_result")
                if st.session_state.get("last_result_key") == cache_key
                else None
            )

            if result is None:
                st.info("Click **Analyze Image** to inspect this image.")
                return

            if result["status"] == "error":
                st.error(f"Inference Error: {result.get('error')}")
                return

            is_fake = result["prediction"] == "LIKELY DEEPFAKE"
            is_borderline = result.get("is_borderline", False)

            if is_borderline:
                card_class = "result-card-borderline"
                text_class = "prediction-borderline-text"
                icon = "⚠️"
            elif is_fake:
                card_class = "result-card-fake"
                text_class = "prediction-fake-text"
                icon = "🚨"
            else:
                card_class = "result-card-real"
                text_class = "prediction-real-text"
                icon = "✅"

            st.markdown(
                f"""
                <div class="{card_class}">
                    <div class="prediction-header {text_class}">{icon} {result['prediction']}</div>
                    <div class="prediction-body">{result['explanation']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            sc1, sc2, sc3 = st.columns(3)
            with sc1:
                st.markdown(
                    f"""
                    <div class="score-card">
                        <div class="score-value" style="color: #F87171;">{result['fake_score_percent']}%</div>
                        <div class="score-label">AI / Fake Score</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with sc2:
                st.markdown(
                    f"""
                    <div class="score-card">
                        <div class="score-value" style="color: #34D399;">{result['real_score_percent']}%</div>
                        <div class="score-label">Real Score</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with sc3:
                st.markdown(
                    f"""
                    <div class="score-card">
                        <div class="score-value" style="color: #60A5FA;">{result['confidence_percent']}%</div>
                        <div class="score-label">Confidence</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            diff_from_thresh = result["fake_score_percent"] - result["threshold_percent"]
            margin_str = (
                f"+{diff_from_thresh:.2f}% above cutoff"
                if diff_from_thresh >= 0
                else f"{abs(diff_from_thresh):.2f}% below cutoff"
            )
            st.markdown(
                f"""
                <div class="margin-box">
                    🎯 <strong>Active Decision Boundary:</strong> Flags as DEEPFAKE when AI/Fake Score ≥ {result['threshold_percent']}% &nbsp;|&nbsp; <strong>Margin:</strong> {margin_str}
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("**Dual Class Score Distribution**")
            st.progress(
                float(result["fake_score"]),
                text=f"AI / Synthetic Score: {result['fake_score_percent']}%",
            )
            st.progress(
                float(result["real_score"]),
                text=f"Authenticity / Real Score: {result['real_score_percent']}%",
            )

            breakdown = result.get("model_breakdown") or {}
            if breakdown:
                agree = result.get("models_agree")
                if agree is True:
                    st.success("🤝 Both CNN models agree on the verdict.")
                elif agree is False:
                    st.warning("⚠️ The two CNN models disagreed — inspect both scores below.")
                with st.expander("🔬 Individual CNN Model Breakdown", expanded=True):
                    for m_label, m_info in breakdown.items():
                        st.markdown(
                            f"**{m_label}** *(weight {int(m_info['weight'] * 100)}%)* — "
                            f"**{m_info['verdict']}** | AI: `{m_info['fake_score_percent']}%` | "
                            f"Real: `{m_info['real_score_percent']}%`"
                        )

            st.markdown("---")
            st.markdown("##### Export Detection Report")
            report_txt = generate_report_text(result, uploaded_file.name)
            report_json = json.dumps(result, indent=2)

            dcol1, dcol2 = st.columns(2)
            with dcol1:
                st.download_button(
                    label="📄 Download Text Report (.txt)",
                    data=report_txt,
                    file_name=f"deepfake_report_{Path(uploaded_file.name).stem}.txt",
                    mime="text/plain",
                    use_container_width=True,
                )
            with dcol2:
                st.download_button(
                    label="📊 Download JSON Report (.json)",
                    data=report_json,
                    file_name=f"deepfake_report_{Path(uploaded_file.name).stem}.json",
                    mime="application/json",
                    use_container_width=True,
                )

            st.markdown(
                f"""
                <div class="disclaimer-box">
                    <strong>Important Forensic Disclaimer:</strong><br>
                    {PREDICTION_DISCLAIMER}
                </div>
                """,
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    main()
