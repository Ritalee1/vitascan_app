# VitaScan — AI-Assisted Cough Screening Demo

VitaScan is a Streamlit research demo that screens a short cough recording
(`.wav`) with a Random Forest model, exploring whether cough audio can
support early respiratory screening in low-resource or remote settings.

> **Disclaimer:** VitaScan is an experimental screening demo for education
> and research. It is **not a medical diagnostic tool** and must not replace
> clinical testing or professional healthcare advice. A screening result
> does not diagnose or rule out any illness.

## Try it

- **Live demo:** https://vitascanapp-8dpncyrrtblsrghymswdtw.streamlit.app/
- Or click **"Try a synthetic sample clip"** in the app to see the workflow
  without recording anything. The sample is synthetic and carries no
  health meaning.

## How it works

1. Upload a clear 1–5 second cough clip in `.wav` format.
2. The app decodes the audio in memory, resamples to 16 kHz, and validates
   duration and silence before screening.
3. Features (librosa): 13 MFCC means (timbre), zero-crossing rate (signal
   energy) and spectral centroid (brightness) — 15 features total.
4. A scikit-learn Random Forest model (`vitascan_model.pkl`, committed in
   this repo) outputs class confidence for its healthy /
   potentially-positive classes. Confidence is not a probability of illness.

## Run locally

```bash
git clone https://github.com/Ritalee1/vitascan_app.git
cd vitascan_app
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run vitascan_app.py
```

Requires Python 3.12 (see `runtime.txt`). Generate a synthetic test clip
with `python scripts/make_sample.py` (writes `sample_cough.wav`).

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (model file included).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in
   with GitHub.
3. **New app** → repository `Ritalee1/vitascan_app`, branch `main`,
   main file path `vitascan_app.py`.
4. Deploy, then paste the app URL into this README and your portfolio.

No secrets are required. Dependencies are pinned in `requirements.txt`;
theme and upload limit live in `.streamlit/config.toml`.

## Repository structure

```
vitascan_app/
├── vitascan_app.py      # Streamlit interface + feature extraction
├── vitascan_model.pkl   # Trained Random Forest model
├── logo.png
├── requirements.txt     # Pinned dependencies
├── runtime.txt          # Python version
├── scripts/make_sample.py
└── .streamlit/config.toml
```

## Model and limitations

- Trained on labelled cough datasets; the positive class merges multiple
  positive subtypes. Performance varies with recording quality, device,
  environment and population, and has not been clinically validated.
- The app validates clip length and silence, but cannot verify that a
  recording is actually a cough.
- Roadmap ideas: deep-learning (CNN/LSTM) classification, broader datasets
  and conditions, mobile-friendly capture.

## Creator

**Ritalee Monde** — AI Operations Specialist; public health + AI.
[GitHub](https://github.com/Ritalee1) ·
[LinkedIn](https://www.linkedin.com/in/ritalee-pamela-monde-990816142/)

## License

MIT — see [LICENSE](LICENSE). Please credit the original creator if you
build upon this work.
