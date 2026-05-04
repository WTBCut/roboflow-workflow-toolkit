"""Muat konfigurasi dari lingkungan (.env + variabel sistem)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    api_url: str
    api_key: str | None
    workspace: str
    workflow: str
    image_input: str
    confidence: float
    webrtc_plan: str
    webrtc_region: str
    processing_timeout: int
    dataset_root: Path


def _f(name: str, default: str) -> str:
    v = os.environ.get(name)
    return v if v is not None and v != "" else default


def _f_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return float(raw)


def _f_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return int(raw)


def get_settings() -> Settings:
    return Settings(
        api_url=_f("ROBOFLOW_API_URL", "https://serverless.roboflow.com"),
        api_key=os.environ.get("ROBOFLOW_API_KEY") or None,
        workspace=_f("ROBOFLOW_WORKSPACE", "as-workspace-u7tqi"),
        workflow=_f(
            "ROBOFLOW_WORKFLOW",
            "find-glove-hairnet-mask-and-my-first-project",
        ),
        image_input=_f("ROBOFLOW_IMAGE_INPUT", "image"),
        confidence=_f_float("ROBOFLOW_CONFIDENCE", 0.4),
        webrtc_plan=_f("ROBOFLOW_WEBRTC_PLAN", "webrtc-gpu-medium"),
        webrtc_region=_f("ROBOFLOW_WEBRTC_REGION", "us"),
        processing_timeout=_f_int("ROBOFLOW_PROCESSING_TIMEOUT", 3600),
        dataset_root=Path(_f("ROBOFLOW_DATASET_OUT", "output")),
    )


def require_api_key(settings: Settings) -> str:
    if not settings.api_key:
        raise SystemExit(
            "ROBOFLOW_API_KEY tidak diatur. Salin .env.example ke .env "
            "lalu isi kunci API."
        )
    return settings.api_key
