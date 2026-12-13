FROM python:3.11-slim

# OpenCV 与 MediaPipe 1.4 Linux 共享库（libmediapipe.so 静态链接 EGL/GLES2，即使 CPU 推理也必须存在）
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    libegl1 \
    libgl1 \
    libgles2 \
    libglib2.0-0 \
    libgomp1 \
    libice6 \
    libsm6 \
    libx11-6 \
    libxcb1 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

# 非 root 用户 (uid=1000) 运行容器
RUN useradd -m -u 1000 user
WORKDIR /app

COPY backend/requirements.deploy.txt /app/backend/requirements.deploy.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.deploy.txt && \
    pip uninstall -y jax jaxlib || true

COPY backend /app/backend
COPY image_folder/anime_pic/3d_anime /app/image_folder/anime_pic/3d_anime

# 构建期预下载 MediaPipe 478 点模型与 BiSeNet ONNX 权重，消除冷启动网络下载与 404 风险
ARG BISENET_MODEL_URL=https://github.com/zijian99/FYP_DigitalMakeup/releases/download/v1.0-models/bisenet.onnx
RUN mkdir -p /app/model_pth && \
    curl -fsSL -o /app/model_pth/face_landmarker.task \
      https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task && \
    curl -fsSL -o /app/model_pth/bisenet.onnx "${BISENET_MODEL_URL}"

RUN chown -R user:user /app

USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONPATH=/app \
    MPLCONFIGDIR=/tmp/matplotlib \
    MALLOC_ARENA_MAX=2 \
    MAX_SESSIONS=5 \
    PREVIEW_MAX_SIDE=640 \
    FULL_MAX_SIDE=1280 \
    LOW_MEMORY_EXPORT=1 \
    MAX_CONCURRENT_RENDERS=1 \
    PORT=10000

# 构建期实测引擎完整加载，提前拦截缺失共享库或模型损坏问题
RUN python -c "from pathlib import Path; from backend.engine.pipeline import PortraitEngine; e = PortraitEngine(Path('/app/model_pth')); print('Engine verified:', e.parser.runtime, e.parser.device)"

EXPOSE 10000

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-10000}"]
