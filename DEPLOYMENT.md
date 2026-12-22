# Deployment Guide

## Why Vercel Fails (`PYTHON_ENTRYPOINT_NOT_FOUND`)
Vercel's Python runtime runs **stateless serverless WSGI/ASGI functions** (Flask, FastAPI, Django) with a strict **250 MB unzipped bundle size limit** and no persistent WebSocket server.

This project is a **Streamlit** web application (`app.py`) running a **Dual-CNN Ensemble** (`PyTorch` + `Transformers` + `TensorFlow`/`Keras` + `models/best_model.keras` + `mkk1135/ai-image-detector`). It requires:
- Persistent WebSocket connections (Streamlit UI)
- `> 2 GB` of ML runtime dependencies + model weights

Because of both constraints, **it cannot run directly as a Vercel Python function**.

---

## Option 1: Hugging Face Spaces — Recommended (Free, 16 GB RAM)
Best option for running both `PyTorch` (`ConvNeXt-Tiny`) and `TensorFlow` (`EfficientNetV2B0`) together smoothly.

1. Go to https://huggingface.co/new-space
2. Choose:
   - **SDK:** `Streamlit`
   - **Hardware:** `CPU basic (free — 2 vCPU, 16 GB RAM)`
   - **Visibility:** Public or Private
3. Push this repository (or connect/mirror from GitHub) to the Space, setting `app_file: app.py` in the Space `README.md` YAML frontmatter:
   ```yaml
   ---
   title: Deepfake Image Detection System
   sdk: streamlit
   app_file: app.py
   ---
   ```
4. The Space installs `requirements.txt` and launches `app.py` automatically.

---

## Option 2: Streamlit Community Cloud (Free)
1. Go to https://share.streamlit.io
2. Click **Create app** → **Deploy a public app from GitHub**
3. Select:
   - **Repository:** `shridharsingh-46/final-deep-fake-detection`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Click **Deploy**.

*(Note: Streamlit Community Cloud's free tier has ~1 GB RAM, which can be tight when loading both PyTorch and TensorFlow simultaneously. If it runs out of memory, use Hugging Face Spaces above.)*

---

## Option 3: Render / Railway (Persistent Container)
Deploy as a Web Service with:
- **Build command:** `pip install -r requirements.txt`
- **Start command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
