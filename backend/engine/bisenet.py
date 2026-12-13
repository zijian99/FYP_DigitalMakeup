"""Standalone BiSeNet face parser supporting ONNX Runtime (preferred) and PyTorch fallback."""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

# CelebAMask-HQ 19-class semantic label indices
CLASS_BG = 0
CLASS_SKIN = 1
CLASS_L_BROW = 2
CLASS_R_BROW = 3
CLASS_L_EYE = 4
CLASS_R_EYE = 5
CLASS_GLASSES = 6
CLASS_L_EAR = 7
CLASS_R_EAR = 8
CLASS_EARRING = 9
CLASS_NOSE = 10
CLASS_MOUTH_INNER = 11
CLASS_UPPER_LIP = 12
CLASS_LOWER_LIP = 13
CLASS_NECK = 14
CLASS_NECKLACE = 15
CLASS_CLOTH = 16
CLASS_HAIR = 17
CLASS_HAT = 18

NUM_CLASSES = 19

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _softmax_c(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=0, keepdims=True)
    exp = np.exp(shifted)
    return (exp / np.sum(exp, axis=0, keepdims=True)).astype(np.float32)


def _build_pytorch_bisenet():
    """延迟导入 PyTorch，避免 ONNX 生产镜像安装 torch/torchvision。"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def _conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
        return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)

    class _BasicBlock(nn.Module):
        def __init__(self, in_chan: int, out_chan: int, stride: int = 1) -> None:
            super().__init__()
            self.conv1 = _conv3x3(in_chan, out_chan, stride)
            self.bn1 = nn.BatchNorm2d(out_chan)
            self.conv2 = _conv3x3(out_chan, out_chan)
            self.bn2 = nn.BatchNorm2d(out_chan)
            self.relu = nn.ReLU(inplace=True)
            self.downsample = None
            if in_chan != out_chan or stride != 1:
                self.downsample = nn.Sequential(
                    nn.Conv2d(in_chan, out_chan, kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm2d(out_chan),
                )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            residual = F.relu(self.bn1(self.conv1(x)))
            residual = self.bn2(self.conv2(residual))
            shortcut = self.downsample(x) if self.downsample is not None else x
            return self.relu(shortcut + residual)

    def _make_layer(in_chan: int, out_chan: int, blocks: int, stride: int = 1) -> nn.Sequential:
        layers = [_BasicBlock(in_chan, out_chan, stride=stride)]
        for _ in range(1, blocks):
            layers.append(_BasicBlock(out_chan, out_chan, stride=1))
        return nn.Sequential(*layers)

    class _Resnet18(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
            self.bn1 = nn.BatchNorm2d(64)
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
            self.layer1 = _make_layer(64, 64, blocks=2, stride=1)
            self.layer2 = _make_layer(64, 128, blocks=2, stride=2)
            self.layer3 = _make_layer(128, 256, blocks=2, stride=2)
            self.layer4 = _make_layer(256, 512, blocks=2, stride=2)

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            x = self.maxpool(F.relu(self.bn1(self.conv1(x))))
            x = self.layer1(x)
            feat8 = self.layer2(x)
            feat16 = self.layer3(feat8)
            feat32 = self.layer4(feat16)
            return feat8, feat16, feat32

    class _ConvBNReLU(nn.Module):
        def __init__(self, in_chan: int, out_chan: int, ks: int = 3, stride: int = 1, padding: int = 1) -> None:
            super().__init__()
            self.conv = nn.Conv2d(in_chan, out_chan, kernel_size=ks, stride=stride, padding=padding, bias=False)
            self.bn = nn.BatchNorm2d(out_chan)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.relu(self.bn(self.conv(x)))

    class _BiSeNetOutput(nn.Module):
        def __init__(self, in_chan: int, mid_chan: int, n_classes: int) -> None:
            super().__init__()
            self.conv = _ConvBNReLU(in_chan, mid_chan, ks=3, stride=1, padding=1)
            self.conv_out = nn.Conv2d(mid_chan, n_classes, kernel_size=1, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv_out(self.conv(x))

    class _AttentionRefinementModule(nn.Module):
        def __init__(self, in_chan: int, out_chan: int) -> None:
            super().__init__()
            self.conv = _ConvBNReLU(in_chan, out_chan, ks=3, stride=1, padding=1)
            self.conv_atten = nn.Conv2d(out_chan, out_chan, kernel_size=1, bias=False)
            self.bn_atten = nn.BatchNorm2d(out_chan)
            self.sigmoid_atten = nn.Sigmoid()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            feat = self.conv(x)
            atten = F.avg_pool2d(feat, feat.size()[2:])
            atten = self.sigmoid_atten(self.bn_atten(self.conv_atten(atten)))
            return torch.mul(feat, atten)

    class _ContextPath(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.resnet = _Resnet18()
            self.arm16 = _AttentionRefinementModule(256, 128)
            self.arm32 = _AttentionRefinementModule(512, 128)
            self.conv_head32 = _ConvBNReLU(128, 128, ks=3, stride=1, padding=1)
            self.conv_head16 = _ConvBNReLU(128, 128, ks=3, stride=1, padding=1)
            self.conv_avg = _ConvBNReLU(512, 128, ks=1, stride=1, padding=0)

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            feat8, feat16, feat32 = self.resnet(x)
            h8, w8 = feat8.size()[2:]
            h16, w16 = feat16.size()[2:]
            h32, w32 = feat32.size()[2:]

            avg = self.conv_avg(F.avg_pool2d(feat32, feat32.size()[2:]))
            avg_up = F.interpolate(avg, (h32, w32), mode="nearest")

            feat32_sum = self.arm32(feat32) + avg_up
            feat32_up = self.conv_head32(F.interpolate(feat32_sum, (h16, w16), mode="nearest"))

            feat16_sum = self.arm16(feat16) + feat32_up
            feat16_up = self.conv_head16(F.interpolate(feat16_sum, (h8, w8), mode="nearest"))
            return feat8, feat16_up, feat32_up

    class _FeatureFusionModule(nn.Module):
        def __init__(self, in_chan: int, out_chan: int) -> None:
            super().__init__()
            self.convblk = _ConvBNReLU(in_chan, out_chan, ks=1, stride=1, padding=0)
            self.conv1 = nn.Conv2d(out_chan, out_chan // 4, kernel_size=1, stride=1, padding=0, bias=False)
            self.conv2 = nn.Conv2d(out_chan // 4, out_chan, kernel_size=1, stride=1, padding=0, bias=False)
            self.relu = nn.ReLU(inplace=True)
            self.sigmoid = nn.Sigmoid()

        def forward(self, fsp: torch.Tensor, fcp: torch.Tensor) -> torch.Tensor:
            feat = self.convblk(torch.cat([fsp, fcp], dim=1))
            atten = F.avg_pool2d(feat, feat.size()[2:])
            atten = self.sigmoid(self.conv2(self.relu(self.conv1(atten))))
            return torch.mul(feat, atten) + feat

    class BiSeNetModel(nn.Module):
        def __init__(self, n_classes: int = NUM_CLASSES) -> None:
            super().__init__()
            self.cp = _ContextPath()
            self.ffm = _FeatureFusionModule(256, 256)
            self.conv_out = _BiSeNetOutput(256, 256, n_classes)
            self.conv_out16 = _BiSeNetOutput(128, 64, n_classes)
            self.conv_out32 = _BiSeNetOutput(128, 64, n_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h, w = x.size()[2:]
            feat_res8, feat_cp8, _ = self.cp(x)
            feat_fuse = self.ffm(feat_res8, feat_cp8)
            out = self.conv_out(feat_fuse)
            return F.interpolate(out, (h, w), mode="bilinear", align_corners=True)

    return BiSeNetModel


def BiSeNetModel(n_classes: int = NUM_CLASSES):
    cls = _build_pytorch_bisenet()
    return cls(n_classes=n_classes)


class FaceParser:
    """优先使用 ONNX Runtime 推理 bisenet.onnx，缺失时自动回退 PyTorch checkpoint。"""

    def __init__(self, weights_or_dir: Path, device: Optional[str] = None) -> None:
        target = Path(weights_or_dir)
        model_dir = target if target.is_dir() else target.parent
        onnx_path = target if target.suffix == ".onnx" else (model_dir / "bisenet.onnx")
        pth_path = target if target.suffix == ".pth" else (model_dir / "79999_iter.pth")

        # 容器首次启动若未打包权重，支持从环境变量指定的 HTTPS 链接自动拉取 ONNX
        model_url = os.environ.get("BISENET_MODEL_URL", "").strip()
        if not onnx_path.exists() and model_url.startswith("https://"):
            model_dir.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(model_url, str(onnx_path))

        self.runtime: str = "onnx"
        self.device: str = "cpu"
        self._ort_session = None
        self._ort_input_name = "input"
        self._torch_model = None
        self._torch_device = None

        if onnx_path.exists():
            import onnxruntime as ort

            providers = ["CPUExecutionProvider"]
            if device == "cuda" or (device is None and "CUDAExecutionProvider" in ort.get_available_providers()):
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            # 关闭常驻内存池预留并限制线程数，显著降低 512MB 免费容器峰值内存
            sess_opts.enable_cpu_mem_arena = False
            sess_opts.enable_mem_pattern = False
            sess_opts.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "2"))
            self._ort_session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)
            self._ort_input_name = self._ort_session.get_inputs()[0].name
            active_provider = self._ort_session.get_providers()[0]
            self.device = "cuda" if "CUDA" in active_provider else "cpu"
            self.runtime = "onnx"
            return

        if not pth_path.exists():
            raise FileNotFoundError(
                f"Neither {onnx_path} nor {pth_path} found. Provide bisenet.onnx or set BISENET_MODEL_URL."
            )

        import torch

        self.runtime = "pytorch"
        self._torch_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.device = str(self._torch_device)
        model = BiSeNetModel(n_classes=NUM_CLASSES)
        state = torch.load(pth_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.to(self._torch_device)
        model.eval()
        self._torch_model = model

    def _infer_512(self, bgr_img: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_LINEAR)
        arr = (resized.astype(np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
        nchw = np.ascontiguousarray(arr.transpose(2, 0, 1)[None, :, :, :], dtype=np.float32)

        if self._ort_session is not None:
            logits = self._ort_session.run(None, {self._ort_input_name: nchw})[0][0]
            return _softmax_c(logits)

        import torch

        tensor = torch.from_numpy(nchw).to(self._torch_device)
        with torch.inference_mode():
            logits = self._torch_model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        return probs.astype(np.float32)

    def parse(
        self,
        bgr_img: np.ndarray,
        face_bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """返回 (probs[19, 512, 512], argmax[512, 512])；宽景小脸自动局部裁切重解析。"""
        h, w = bgr_img.shape[:2]
        full_probs = self._infer_512(bgr_img)

        if face_bbox is not None:
            x1, y1, x2, y2 = face_bbox
            fw = max(1, x2 - x1)
            fh = max(1, y2 - y1)
            face_area_ratio = (fw * fh) / float(max(1, h * w))
            if face_area_ratio < 0.16:
                cx = 0.5 * (x1 + x2)
                cy = 0.5 * (y1 + y2)
                side = int(max(fw, fh) * 2.4)
                cx1 = max(0, int(cx - side * 0.5))
                cy1 = max(0, int(cy - side * 0.6))
                cx2 = min(w, cx1 + side)
                cy2 = min(h, cy1 + side)
                if (cx2 - cx1) >= 64 and (cy2 - cy1) >= 64:
                    crop_probs = self._infer_512(bgr_img[cy1:cy2, cx1:cx2])
                    rx1 = int(round(cx1 * 512 / w))
                    ry1 = int(round(cy1 * 512 / h))
                    rx2 = max(rx1 + 1, int(round(cx2 * 512 / w)))
                    ry2 = max(ry1 + 1, int(round(cy2 * 512 / h)))
                    crop_resized = np.stack(
                        [
                            cv2.resize(crop_probs[c], (rx2 - rx1, ry2 - ry1), interpolation=cv2.INTER_LINEAR)
                            for c in range(NUM_CLASSES)
                        ],
                        axis=0,
                    )
                    blend = np.ones((ry2 - ry1, rx2 - rx1), dtype=np.float32)
                    pad = max(4, min(ry2 - ry1, rx2 - rx1) // 10)
                    blend[:pad, :] *= np.linspace(0, 1, pad, dtype=np.float32)[:, None]
                    blend[-pad:, :] *= np.linspace(1, 0, pad, dtype=np.float32)[:, None]
                    blend[:, :pad] *= np.linspace(0, 1, pad, dtype=np.float32)[None, :]
                    blend[:, -pad:] *= np.linspace(1, 0, pad, dtype=np.float32)[None, :]
                    full_probs[:, ry1:ry2, rx1:rx2] = (
                        crop_resized * blend[None, :, :]
                        + full_probs[:, ry1:ry2, rx1:rx2] * (1.0 - blend[None, :, :])
                    )

        parsing = np.argmax(full_probs, axis=0).astype(np.uint8)
        return full_probs, parsing
