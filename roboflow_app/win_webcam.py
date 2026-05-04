"""Perbaikan webcam di Windows: DirectShow menggantikan MSMF yang sering error."""

from __future__ import annotations

import sys
from typing import Any


def apply_dshow_capture_patch() -> None:
    """Patch inference_sdk: VideoCapture indeks memakai cv2.CAP_DSHOW."""
    if sys.platform != "win32":
        return

    import cv2
    from aiortc import VideoStreamTrack
    from inference_sdk.webrtc import sources as rtc_sources

    cls = rtc_sources._OpenCVVideoTrack
    if getattr(cls, "_roboflow_app_dshow_patched", False):
        return

    def __init__(self, source: Any, error_name: str) -> None:  # noqa: ANN401
        VideoStreamTrack.__init__(self)
        if isinstance(source, int):
            self._cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        else:
            self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open {error_name}: {source}")
        self._error_name = error_name

    cls.__init__ = __init__  # type: ignore[method-assign]
    cls._roboflow_app_dshow_patched = True
