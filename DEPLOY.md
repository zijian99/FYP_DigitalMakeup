# Free Deployment Guide (Vercel Frontend + Hugging Face Spaces Backend)

This project is pre-configured for **zero-cost cloud deployment**:
- **Frontend (Vue 3 + Vite)** → **Vercel** (free global CDN)
- **Backend (FastAPI + ONNX Runtime + MediaPipe + OpenCV)** → **Hugging Face Spaces (Docker SDK)** (free **2 vCPU / 16 GB RAM**, no PyTorch bloat thanks to `bisenet.onnx`)

---

## Step 1: Deploy Backend on Hugging Face Spaces (Free, 16 GB RAM)

1. Go to [https://huggingface.co/new-space](https://huggingface.co/new-space):
   - **Space name**: e.g. `lumina-studio-api`
   - **SDK**: select **Docker** → **Blank**
   - **Hardware**: **CPU basic · 2 vCPU · 16 GB** (Free)
   - **Visibility**: Public (so your Vercel frontend can reach `/api/*` without HF auth headers)

2. Push this repo to your Space (or upload the files via the HF web UI):
   ```bash
   git remote add hf https://huggingface.co/spaces/<YOUR_HF_USERNAME>/lumina-studio-api
   git push hf main
   ```

3. Upload `model_pth/bisenet.onnx` (~51 MB) into the Space's `model_pth/` folder:
   - **Option 1 (Web UI, easiest)**: Open your Space → **Files** → **Add file** → **Upload files**, upload your local `model_pth/bisenet.onnx` into `model_pth/bisenet.onnx`.
   - **Option 2 (Env var)**: Host `bisenet.onnx` on any HTTPS link (e.g. a GitHub Release or HF Model repo) and set `BISENET_MODEL_URL=https://...` in Space **Settings → Variables and secrets**.
   - *(Need to regenerate `bisenet.onnx` locally? Run `python -m backend.scripts.export_bisenet_onnx`.)*

4. Once the Space status turns **Running**, verify your backend URL:
   ```
   https://<YOUR_HF_USERNAME>-lumina-studio-api.hf.space/api/health
   ```
   It should return:
   ```json
   {"status":"ok","device":"cpu","runtime":"onnx"}
   ```

---

## Step 2: Deploy Frontend on Vercel (Free)

1. Go to [https://vercel.com/new](https://vercel.com/new) and import `zijian99/FYP_DigitalMakeup`.
2. Set **Root Directory** to `frontend`.
3. Under **Environment Variables**, add:
   - **Name**: `VITE_API_BASE_URL`
   - **Value**: `https://<YOUR_HF_USERNAME>-lumina-studio-api.hf.space` *(no trailing slash)*
4. Click **Deploy**. Copy your live Vercel URL (e.g. `https://lumina-studio.vercel.app`).

---

## Step 3: Allow Your Vercel Domain in Backend CORS

1. Open your Hugging Face Space → **Settings → Variables and secrets → New variable**:
   - **Name**: `ALLOWED_ORIGINS`
   - **Value**: `https://lumina-studio.vercel.app` *(comma-separated if you have custom domains)*
   - *(Optional, for Vercel preview PR URLs)*: add `ALLOWED_ORIGIN_REGEX` = `^https://lumina-studio-.*\.vercel\.app$`
2. HF Space restarts automatically (~10s). Open your Vercel URL and you're live!

---

## Notes on Free Tier Behavior
- Hugging Face Free Spaces sleep after **48 hours** of zero traffic; the first request after sleep takes ~15–25s to wake, and subsequent previews run in ~150–350 ms.
- Because `Dockerfile` uses `backend/requirements.deploy.txt` (`onnxruntime` + `opencv-python-headless`, no `torch`), container RAM stays around ~250–400 MB.
