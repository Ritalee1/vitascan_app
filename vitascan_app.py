"""VitaScan — AI-assisted cough screening demo (Streamlit).

Screening/research demo only. Not a medical diagnostic tool.
Feature extraction matches the trained model: 13 MFCC means +
zero-crossing rate + spectral centroid = 15 features.
"""

from __future__ import annotations

import io
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "vitascan_model.pkl"
LOGO_PATH = BASE_DIR / "logo.png"
SAMPLE_RATE = 16_000
MIN_DURATION_S = 0.3
MAX_DURATION_S = 30.0
SILENCE_RMS_THRESHOLD = 1e-4

st.set_page_config(
    page_title="VitaScan — Cough Screening Demo",
    page_icon="🩺",
    layout="centered",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading screening model…")
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}. "
            "It should be committed in the repository root next to this app."
        )
    return joblib.load(MODEL_PATH)


def extract_features(y: np.ndarray, sr: int) -> np.ndarray:
    """Return the 15-feature vector the model was trained on."""
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y)[0]))
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)[0]))
    features = np.append(np.mean(mfcc.T, axis=0), [zcr, centroid])
    return features.astype(float)


def decode_audio(raw: bytes) -> tuple[np.ndarray, int]:
    """Decode uploaded audio bytes to mono float32 at SAMPLE_RATE."""
    data, sr = sf.read(io.BytesIO(raw), always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    y = data.astype(np.float32)
    if sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
        sr = SAMPLE_RATE
    return y, sr


def validate_audio(y: np.ndarray, sr: int) -> str | None:
    duration = len(y) / sr if sr else 0
    if duration < MIN_DURATION_S:
        return (
            f"That recording is only {duration:.2f}s long. "
            "Please upload a cough recording of at least a second or two."
        )
    if duration > MAX_DURATION_S:
        return (
            f"That recording is {duration:.0f}s long. "
            f"Please trim it to under {MAX_DURATION_S:.0f} seconds — "
            "a short cough clip works best."
        )
    if float(np.sqrt(np.mean(y**2))) < SILENCE_RMS_THRESHOLD:
        return (
            "That recording sounds silent or almost silent. "
            "Please check your microphone and upload a clearer cough recording."
        )
    return None


def synthetic_sample() -> tuple[np.ndarray, int]:
    """Generate a short cough-like burst so visitors can try the pipeline.

    This is synthetic noise shaped like a cough envelope — it demonstrates
    the workflow only and carries no health meaning.
    """
    rng = np.random.default_rng(42)
    sr = SAMPLE_RATE
    t = np.arange(int(1.2 * sr)) / sr
    envelope = np.exp(-((t - 0.25) ** 2) / 0.01) + 0.6 * np.exp(
        -((t - 0.7) ** 2) / 0.02
    )
    tone = np.sin(2 * np.pi * 180 * t) + 0.5 * np.sin(2 * np.pi * 420 * t)
    y = (envelope * (0.6 * tone + 0.4 * rng.standard_normal(len(t)))).astype(
        np.float32
    )
    y /= np.max(np.abs(y)) + 1e-9
    return y * 0.8, sr


def run_screening(y: np.ndarray, sr: int) -> None:
    problem = validate_audio(y, sr)
    if problem:
        st.warning(problem)
        return

    try:
        model = load_model()
    except Exception as exc:  # model missing/corrupt: explain, don't crash
        st.error(f"Could not load the screening model. {exc}")
        return

    features = extract_features(y, sr)
    expected = getattr(model, "n_features_in_", len(features))
    if len(features) != expected:
        st.error(
            f"Feature mismatch: extracted {len(features)} features, "
            f"model expects {expected}. Please report this issue."
        )
        return

    probas = model.predict_proba(features.reshape(1, -1))[0]
    labels = [str(c) for c in model.classes_]
    best = int(np.argmax(probas))
    best_label = labels[best].lower()

    st.subheader("Screening result")
    if "positive" in best_label:
        st.warning(
            "This cough pattern screened closer to the model's "
            "**potentially positive** class. This is not a diagnosis — "
            "if you have symptoms, please seek clinical testing and care."
        )
    else:
        st.success(
            "This cough pattern screened closer to the model's "
            "**healthy** class. This is not a diagnosis and does not "
            "rule out illness — seek care if you have symptoms."
        )

    chart = pd.DataFrame(
        {"Class": [label.capitalize() for label in labels],
         "Model confidence": probas}
    ).set_index("Class")
    st.bar_chart(chart, y="Model confidence")
    st.caption(
        "Confidence shows how the model weighted the classes for this clip; "
        "it is not a probability of illness."
    )

    with st.expander("Audio & feature summary"):
        duration = len(y) / sr
        cols = st.columns(3)
        cols[0].metric("Duration", f"{duration:.2f} s")
        cols[1].metric("Sample rate", f"{sr:,} Hz")
        cols[2].metric("Features", f"{len(features)}")
        st.write(
            "Features: 13 MFCC means (timbre), zero-crossing rate (signal "
            "energy) and spectral centroid (brightness), matching the "
            "Random Forest model's training inputs."
        )


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("About VitaScan")
    st.write(
        "VitaScan is a research demo exploring whether cough audio can "
        "support early respiratory screening in low-resource or remote "
        "settings, using only a short voice recording."
    )
    st.subheader("How it works")
    st.markdown(
        "1. Upload a short `.wav` cough recording (or try the sample).\n"
        "2. The app extracts MFCC, zero-crossing-rate and spectral-centroid "
        "features with librosa.\n"
        "3. A Random Forest model (scikit-learn) screens the clip against "
        "its healthy / potentially-positive classes."
    )
    st.subheader("Limitations")
    st.markdown(
        "- Trained on labelled cough datasets; performance varies with "
        "recording quality, device and population.\n"
        "- Synthetic sample audio only demonstrates the workflow.\n"
        "- Not validated for clinical use."
    )
    st.markdown(
        "[GitHub](https://github.com/Ritalee1/vitascan_app) · "
        "[LinkedIn](https://www.linkedin.com/in/ritalee-pamela-monde-990816142/)"
    )

# ------------------------------------------------------------------- main
if LOGO_PATH.exists():
    st.image(str(LOGO_PATH), width=110)
st.title("VitaScan")
st.markdown("**AI-assisted respiratory cough screening — research demo**")
st.write(
    "Upload a short cough recording in `.wav` format to see how the model "
    "screens it. Listen to your health. Detect early. Act wisely."
)
st.warning(
    "**Disclaimer:** VitaScan is an experimental screening demo for "
    "education and research. It is **not a medical diagnostic tool** and "
    "must not replace clinical testing or professional healthcare advice.",
    icon="⚠️",
)

uploaded = st.file_uploader(
    "Upload a cough recording (.wav)", type=["wav"],
    help="A clear 1–5 second cough clip works best.",
)
use_sample = st.button("Try a synthetic sample clip")

if uploaded is not None:
    raw = uploaded.getvalue()
    st.audio(raw, format="audio/wav")
    try:
        y, sr = decode_audio(raw)
    except Exception:
        st.error(
            "Could not read that file as audio. Please upload a valid "
            "`.wav` recording."
        )
    else:
        run_screening(y, sr)
elif use_sample:
    y, sr = synthetic_sample()
    buffer = io.BytesIO()
    sf.write(buffer, y, sr, format="WAV")
    st.audio(buffer.getvalue(), format="audio/wav")
    st.caption("Synthetic cough-like clip — workflow demo only.")
    run_screening(y, sr)

st.divider()
st.markdown(
    "<p style='text-align:center'>Built by <strong>Ritalee Monde</strong> · "
    "AI for Public Health · "
    "<a href='https://github.com/Ritalee1'>GitHub</a> · "
    "<a href='https://www.linkedin.com/in/ritalee-pamela-monde-990816142/'>"
    "LinkedIn</a></p>",
    unsafe_allow_html=True,
)
