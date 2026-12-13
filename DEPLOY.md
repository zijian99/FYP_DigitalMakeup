# Free Deployment Guide ($0 / No Credit Card): Render + Vercel

Deploy the full stack for **$0/month with no credit card**:
- **Frontend (Vue 3 + Vite)** → **Vercel Free** (global CDN)
- **Backend (FastAPI + ONNX Runtime + MediaPipe + OpenCV)** → **Render Free Docker Web Service** (512 MB RAM, 750 free hours/month, no credit card)

Because BiSeNet runs via **ONNX Runtime** (no PyTorch) with `uint8` compressed soft masks and ephemeral full-resolution exports, the backend fits inside Render Free's 512 MB RAM ceiling.

---

## Step 1: Host `bisenet.onnx` (50 MB) for Free on GitHub Releases

Render clones your GitHub repo (`model_pth/bisenet.onnx` is gitignored so your repo stays light). Publish `bisenet.onnx` once as a free GitHub Release asset so Render downloads it automatically on startup:

```powershell
gh release create v1.0-models model_pth/bisenet.onnx --title "v1.0 Models" --notes "BiSeNet ONNX weights for Lumina Studio"
```

Your direct model URL will be:
```
https://github.com/zijian99/FYP_DigitalMakeup/releases/download/v1.0-models/bisenet.onnx
```

---

## Step 2: Deploy Backend on Render (Free, No Credit Card)

1. Go to [https://dashboard.render.com/blueprint/new](https://dashboard.render.com/blueprint/new) (or **New → Web Service → Docker**) and connect `zijian99/FYP_DigitalMakeup`.
2. Render automatically detects [render.yaml](./render.yaml) (Free Docker plan, `MAX_SESSIONS=3`, `FULL_MAX_SIDE=1600`, health check `/api/health`).
3. Fill in the prompted environment variables:
   - `BISENET_MODEL_URL` = `https://github.com/zijian99/FYP_DigitalMakeup/releases/download/v1.0-models/bisenet.onnx`
   - `ALLOWED_ORIGINS` = *(leave blank for now; set after Step 3)*
4. Click **Apply** and wait for the Docker build (~2–3 min). Verify your backend URL:
   ```
   https://<your-render-service>.onrender.com/api/health
   ```
   Expected response: `{"status":"ok","device":"cpu","runtime":"onnx"}`.

---

## Step 3: Deploy Frontend on Vercel (Free)

1. Go to [https://vercel.com/new](https://vercel.com/new) and import `zijian99/FYP_DigitalMakeup`.
2. Set **Root Directory** to `frontend`.
3. Add Environment Variable:
   - **Name**: `VITE_API_BASE_URL`
   - **Value**: `https://<your-render-service>.onrender.com` *(no trailing slash)*
4. Click **Deploy** and copy your Vercel URL (e.g. `https://lumina-studio.vercel.app`).

---

## Step 4: Connect CORS on Render

1. Open your Render service → **Environment** → edit `ALLOWED_ORIGINS`:
   - `ALLOWED_ORIGINS` = `https://lumina-studio.vercel.app`
   - *(Optional, for Vercel preview URLs)* `ALLOWED_ORIGIN_REGEX` = `^https://lumina-studio-.*\.vercel\.app$`
2. Save changes (Render restarts in ~15s). Open your Vercel site and test!

---

## Free Tier Notes
- **Render Free spin-down**: Services sleep after **15 minutes** of inactivity; the first request after sleep takes ~30–50s to wake, then previews run normally.
- **Alternative (0-sleep 24/7 free)**: **Oracle Cloud Always Free ARM VM** (up to 4 OCPU / 24 GB RAM) can run the exact same `Dockerfile` with zero sleep if you have an Oracle Cloud account.
