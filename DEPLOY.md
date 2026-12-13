# Free Deployment Guide ($0 / No Credit Card): Render + Vercel

Deploy the full stack for **$0/month with no credit card**:
- **Frontend (Vue 3 + Vite)** → **Vercel Free** (global CDN)
- **Backend (FastAPI + ONNX Runtime + MediaPipe + OpenCV)** → **Render Free Docker Web Service** (512 MB RAM, 750 free hours/month, no credit card)

Because BiSeNet runs via **ONNX Runtime** (no PyTorch) with `uint8` compressed soft masks and ephemeral full-resolution exports, the backend fits inside Render Free's 512 MB RAM ceiling.

---

## Step 1: Deploy Backend on Render (Free, No Credit Card)

`Dockerfile` automatically downloads `face_landmarker.task` and `bisenet.onnx` (from GitHub Release `v1.0-models`) at build time and verifies the engine starts cleanly inside the Linux container.

1. Go to [https://dashboard.render.com/blueprint/new](https://dashboard.render.com/blueprint/new) (or **New → Web Service → Docker**) and connect `zijian99/FYP_DigitalMakeup`.
2. Render automatically detects [render.yaml](./render.yaml) (Free Docker plan, `MAX_SESSIONS=3`, `FULL_MAX_SIDE=1600`, health check `/api/health`).
3. Leave `ALLOWED_ORIGINS` blank for now (you will set it in Step 3 after Vercel gives you your frontend URL) and click **Apply**.
4. Once status turns **Live**, verify your backend URL:
   ```
   https://<your-render-service>.onrender.com/api/health
   ```
   Expected response: `{"status":"ok","device":"cpu","runtime":"onnx"}`.

---

## Step 2: Deploy Frontend on Vercel (Free)

1. Go to [https://vercel.com/new](https://vercel.com/new) and import `zijian99/FYP_DigitalMakeup`.
2. Set **Root Directory** to `frontend`.
3. Add Environment Variable:
   - **Name**: `VITE_API_BASE_URL`
   - **Value**: `https://<your-render-service>.onrender.com` *(no trailing slash)*
4. Click **Deploy** and copy your Vercel URL (e.g. `https://lumina-studio.vercel.app`).

---

## Step 3: Connect CORS on Render

1. Open your Render service → **Environment** → set:
   - `ALLOWED_ORIGINS` = `https://lumina-studio.vercel.app`
   - *(Optional, for Vercel preview URLs)* `ALLOWED_ORIGIN_REGEX` = `^https://lumina-studio-.*\.vercel\.app$`
2. Save changes (Render restarts in ~15s). Open your Vercel site and test!

---

## Free Tier Notes
- **Render Free spin-down**: Services sleep after **15 minutes** of inactivity; the first request after sleep takes ~30–50s to wake, then previews run normally.
- **Alternative (0-sleep 24/7 free)**: **Oracle Cloud Always Free ARM VM** (up to 4 OCPU / 24 GB RAM) can run the exact same `Dockerfile` with zero sleep if you have an Oracle Cloud account.
