"""Pembuatan InferenceHTTPClient dari Settings."""

from __future__ import annotations

from dataclasses import replace

from inference_sdk import InferenceHTTPClient
from inference_sdk.http.entities import VisualisationResponseFormat

from roboflow_app.config import Settings, require_api_key


def make_http_client(settings: Settings) -> InferenceHTTPClient:
    return InferenceHTTPClient(
        api_url=settings.api_url,
        api_key=require_api_key(settings),
    )


def make_webrtc_client(settings: Settings) -> InferenceHTTPClient:
    """Alias eksplisit: WebRTC memakai instance yang sama; .webrtc diisi lazy."""
    return InferenceHTTPClient.init(
        api_url=settings.api_url,
        api_key=require_api_key(settings),
    )


def configure_numpy_visualization(client: InferenceHTTPClient) -> None:
    """Decode field gambar workflow ke ndarray BGR (bukan string base64 mentah)."""
    cfg = replace(
        client.inference_configuration,
        output_visualisation_format=VisualisationResponseFormat.NUMPY,
    )
    client.configure(cfg)
