"""StreamConfig standar untuk sesi WebRTC."""

from __future__ import annotations

from inference_sdk.webrtc.config import StreamConfig

from roboflow_app.config import Settings


def workflow_params(settings: Settings) -> dict:
    return {"confidence": settings.confidence}


def stream_config_for_live_view(settings: Settings) -> StreamConfig:
    return StreamConfig(
        stream_output=["visualization"],
        data_output=["predictions"],
        processing_timeout=settings.processing_timeout,
        requested_plan=settings.webrtc_plan,
        requested_region=settings.webrtc_region,
        workflow_parameters=workflow_params(settings),
    )


def stream_config_for_video_file(settings: Settings) -> StreamConfig:
    return StreamConfig(
        stream_output=[],
        data_output=["visualization", "predictions"],
        realtime_processing=False,
        requested_plan=settings.webrtc_plan,
        requested_region=settings.webrtc_region,
        processing_timeout=settings.processing_timeout,
        workflow_parameters=workflow_params(settings),
    )
