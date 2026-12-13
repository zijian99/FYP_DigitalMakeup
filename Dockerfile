FROM python:3.11-slim

# OpenCV / MediaPipe 运行时基础共享库
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces 要求非 root 用户 (uid=1000) 运行容器
RUN useradd -m -u 1000 user
WORKDIR /app

COPY backend/requirements.deploy.txt /app/backend/requirements.deploy.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.deploy.txt

COPY backend /app/backend
COPY image_folder/anime_pic/3d_anime /app/image_folder/anime_pic/3d_anime

# 下载官方 MediaPipe 478 点模型（3.7 MB）；bisenet.onnx 可随 Space 上传或通过 BISENET_MODEL_URL 拉取
RUN mkdir -p /app/model_pth && \
    curl -fsSL -o /app/model_pth/face_landmarker.task \
    https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

# 若仓库中已放好 bisenet.onnx 则自动打入镜像（不强制失败以兼容 BISENET_MODEL_URL 模式）
COPY model_pth /app/model_pth
RUN chown -R user:user /app

USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONPATH=/app \
    PORT=10000

EXPOSE 10000

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-10000}"]
