"""In-memory LRU + TTL session store caching portrait images and parsed soft masks."""

from __future__ import annotations

import os
import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from backend.engine.pipeline import FaceAnalysis

PREVIEW_MAX_SIDE = int(os.environ.get("PREVIEW_MAX_SIDE", "768"))
FULL_MAX_SIDE = int(os.environ.get("FULL_MAX_SIDE", "2400"))
DEFAULT_MAX_SESSIONS = max(1, int(os.environ.get("MAX_SESSIONS", "6")))


def resize_max_side(bgr: np.ndarray, max_side: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return bgr.copy()
    scale = max_side / float(longest)
    return cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)


@dataclass
class ReferenceBundle:
    full_bgr: np.ndarray
    preview_bgr: np.ndarray
    preview_analysis: FaceAnalysis
    full_analysis: Optional[FaceAnalysis] = None


@dataclass
class EditSession:
    session_id: str
    full_bgr: np.ndarray
    preview_bgr: np.ndarray
    preview_analysis: FaceAnalysis
    full_analysis: Optional[FaceAnalysis] = None
    reference: Optional[ReferenceBundle] = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    last_access: float = field(default_factory=time.monotonic)


class SessionStore:
    """线程安全的会话缓存；上限 16 个活跃会话、30 分钟无操作自动过期。"""

    def __init__(self, max_sessions: int = DEFAULT_MAX_SESSIONS, ttl_seconds: float = 1800.0) -> None:
        self._max_sessions = max_sessions
        self._ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._items: OrderedDict[str, EditSession] = OrderedDict()

    def _evict_locked(self) -> None:
        now = time.monotonic()
        expired = [k for k, v in self._items.items() if (now - v.last_access) > self._ttl_seconds]
        for k in expired:
            self._items.pop(k, None)
        while len(self._items) >= self._max_sessions:
            self._items.popitem(last=False)

    def create(self, full_bgr: np.ndarray, preview_bgr: np.ndarray, preview_analysis: FaceAnalysis) -> EditSession:
        session_id = secrets.token_urlsafe(16)
        session = EditSession(
            session_id=session_id,
            full_bgr=full_bgr,
            preview_bgr=preview_bgr,
            preview_analysis=preview_analysis,
        )
        with self._lock:
            self._evict_locked()
            self._items[session_id] = session
        return session

    def get(self, session_id: str) -> Optional[EditSession]:
        with self._lock:
            session = self._items.get(session_id)
            if session is None:
                return None
            if (time.monotonic() - session.last_access) > self._ttl_seconds:
                self._items.pop(session_id, None)
                return None
            session.last_access = time.monotonic()
            self._items.move_to_end(session_id)
            return session

    def delete(self, session_id: str) -> None:
        with self._lock:
            self._items.pop(session_id, None)
