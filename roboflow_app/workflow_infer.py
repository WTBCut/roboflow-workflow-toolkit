"""Inferensi workflow satu gambar (HTTP)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from inference_sdk import InferenceHTTPClient

from roboflow_app.clients import (
    configure_numpy_visualization,
    make_http_client,
)
from roboflow_app.config import Settings, require_api_key


def run_workflow_on_image(
    settings: Settings,
    image_path: Path,
    use_cache: bool,
) -> list[dict[str, Any]]:
    client = make_http_client(settings)
    configure_numpy_visualization(client)
    return client.run_workflow(
        workspace_name=settings.workspace,
        workflow_id=settings.workflow,
        images={settings.image_input: str(image_path.resolve())},
        parameters={"confidence": settings.confidence},
        use_cache=use_cache,
    )


def run_workflow_on_image_client(
    client: InferenceHTTPClient,
    settings: Settings,
    image_path: Path,
    use_cache: bool,
) -> list[dict[str, Any]]:
    """Pakai klien yang sudah dikonfigurasi (batch, hindari buat ulang)."""
    return client.run_workflow(
        workspace_name=settings.workspace,
        workflow_id=settings.workflow,
        images={settings.image_input: str(image_path.resolve())},
        parameters={"confidence": settings.confidence},
        use_cache=use_cache,
    )


def ensure_client_configured(settings: Settings) -> InferenceHTTPClient:
    require_api_key(settings)
    client = make_http_client(settings)
    configure_numpy_visualization(client)
    return client
