"""Implementasi mode image / webcam / video / RTSP."""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from inference_sdk.webrtc import (
    RTSPSource,
    VideoFileSource,
    WebcamSource,
)
from inference_sdk.webrtc.session import VideoMetadata

from roboflow_app.clients import make_webrtc_client
from roboflow_app.config import Settings
from roboflow_app.win_webcam import apply_dshow_capture_patch
from roboflow_app.workflow_infer import (
    ensure_client_configured,
    run_workflow_on_image,
    run_workflow_on_image_client,
)
from roboflow_app.workflow_io import first_visualization_bgr
from roboflow_app.yolo_labels import (
    copy_image_write_label,
    dataset_paths_for_image,
    extract_predictions_block,
    merge_data_yaml,
    predictions_to_yolo_lines,
)
from roboflow_app.stream_setup import (
    stream_config_for_live_view,
    stream_config_for_video_file,
)


_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _is_annotated_skip(path: Path) -> bool:
    return "_annotated" in path.stem.lower()


def _iter_images_under(root: Path) -> Iterable[Path]:
    root = root.resolve()
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() not in _IMAGE_EXT:
            continue
        if _is_annotated_skip(p):
            continue
        yield p


def run_image(
    settings: Settings,
    image_path: Path,
    use_cache: bool,
    annotate_path: Path | None,
    json_only: bool,
    dataset_root: Path | None,
    no_dataset: bool,
) -> None:
    result = run_workflow_on_image(settings, image_path, use_cache=use_cache)

    root = dataset_root if dataset_root is not None else settings.dataset_root
    if not json_only and not no_dataset:
        block = extract_predictions_block(result)
        lines, id_names = predictions_to_yolo_lines(block or {})
        scan_root = image_path.parent.resolve()
        dest_img, dest_lbl = dataset_paths_for_image(
            image_path.resolve(), scan_root, root.resolve()
        )
        copy_image_write_label(image_path.resolve(), dest_img, dest_lbl, lines)
        merge_data_yaml(root.resolve(), id_names)
        print(
            "Dataset YOLO (salinan gambar + label):\n"
            f"  gambar -> {dest_img}\n"
            f"  label  -> {dest_lbl}",
            flush=True,
        )

    if not json_only:
        default_out = image_path.with_name(
            f"{image_path.stem}_annotated{image_path.suffix}"
        )
        target = annotate_path or default_out
        print(
            "Output gambar (lokal di PC Anda; API ini tidak mengunggah ke "
            "dataset / dashboard Roboflow otomatis):\n"
            f"  -> {target.resolve()}",
            flush=True,
        )
        vis = first_visualization_bgr(result)
        if vis is not None:
            _name, bgr = vis
            out = annotate_path or default_out
            out.parent.mkdir(parents=True, exist_ok=True)
            if cv2.imwrite(str(out), bgr):
                print(f"Gambar ber-anotasi disimpan: {out.resolve()}")
            else:
                print(
                    "Gagal menulis file gambar ber-anotasi.",
                    file=sys.stderr,
                )
        else:
            print(
                "Tidak ada tensor gambar di output workflow "
                "(cek nama blok output / workflow).",
                file=sys.stderr,
            )

    safe_print = json.dumps(_json_safe(result), indent=2, ensure_ascii=False)
    print(safe_print)


def run_export_yolo_folder(
    settings: Settings,
    input_dir: Path,
    dataset_root: Path | None,
    use_cache: bool,
    continue_on_error: bool,
    skip_existing: bool = False,
) -> None:
    """Inferensi semua gambar di bawah input_dir; isi dataset_root/images + labels."""
    root = (dataset_root or settings.dataset_root).resolve()
    scan = input_dir.resolve()
    client = ensure_client_configured(settings)
    merged_names: dict[int, str] = {}
    n_ok = 0
    n_err = 0
    n_skip = 0
    paths = list(_iter_images_under(scan))
    total = len(paths)
    if total == 0:
        exts = ", ".join(sorted(_IMAGE_EXT))
        print(
            f"Tidak ada gambar di bawah {scan} (ekstensi: {exts}; "
            "bukan *_annotated*).",
            flush=True,
        )
        merge_data_yaml(root, merged_names)
        return
    for idx, img_path in enumerate(paths, start=1):
        rel = img_path.relative_to(scan)
        dest_img, dest_lbl = dataset_paths_for_image(img_path, scan, root)
        if skip_existing and dest_img.is_file() and dest_lbl.is_file():
            print(
                f"[{idx}/{total}] SKIP {rel} (sudah ada di dataset)",
                flush=True,
            )
            n_skip += 1
            continue
        try:
            print(
                f"[{idx}/{total}] Memproses {rel} ...",
                flush=True,
            )
            result = run_workflow_on_image_client(
                client, settings, img_path, use_cache=use_cache
            )
            block = extract_predictions_block(result)
            lines, id_names = predictions_to_yolo_lines(block or {})
            copy_image_write_label(img_path, dest_img, dest_lbl, lines)
            merged_names.update(id_names)
            merge_data_yaml(root, merged_names)
            print(f"OK {rel} -> {dest_lbl.name}", flush=True)
            n_ok += 1
        except Exception as e:
            n_err += 1
            print(f"ERR {img_path}: {e}", file=sys.stderr, flush=True)
            if not continue_on_error:
                raise
    merge_data_yaml(root, merged_names)
    print(
        f"Selesai: {n_ok} inferensi, {n_skip} dilewati, {n_err} gagal "
        f"-> {root / 'images'}, {root / 'labels'}, {root / 'data.yaml'}",
        flush=True,
    )


def _json_safe(obj: Any) -> Any:
    """Ubah ndarray menjadi ringkasan agar bisa di-json-kan."""
    if isinstance(obj, np.ndarray):
        return {
            "__ndarray__": True,
            "shape": list(obj.shape),
            "dtype": str(obj.dtype),
        }
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    return obj


_WIN_TITLE = "Workflow Output"


def _prepare_preview_window(width: int, height: int) -> None:
    """Buat jendela lebih awal agar user melihat OpenCV hidup sebelum frame server."""
    cv2.namedWindow(_WIN_TITLE, cv2.WINDOW_NORMAL)
    try:
        cv2.resizeWindow(_WIN_TITLE, min(width, 1280), min(height, 720))
    except cv2.error:
        pass
    h, w = max(height, 1), max(width, 1)
    placeholder = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.putText(
        placeholder,
        "Menunggu stream dari Roboflow...",
        (24, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (200, 200, 200),
        2,
        cv2.LINE_AA,
    )
    cv2.imshow(_WIN_TITLE, placeholder)
    cv2.waitKey(1)


def run_webcam(
    settings: Settings,
    width: int,
    height: int,
    device_id: int = 0,
) -> None:
    apply_dshow_capture_patch()
    print(
        "Webcam: jendela OpenCV akan muncul. Jika tidak terlihat, coba Alt+Tab "
        "atau cek taskbar. Tekan tombol q di jendela itu untuk keluar.\n"
        "Catatan: inference lewat API tidak otomatis muncul sebagai file di "
        "dashboard project; hasil live hanya di jendela ini + log di terminal.",
        flush=True,
    )
    _prepare_preview_window(width, height)

    client = make_webrtc_client(settings)
    source = WebcamSource(device_id=device_id, resolution=(width, height))
    config = stream_config_for_live_view(settings)

    session = client.webrtc.stream(
        source=source,
        workflow=settings.workflow,
        workspace=settings.workspace,
        image_input=settings.image_input,
        config=config,
    )

    @session.on_frame
    def show_frame(frame: np.ndarray, _metadata: VideoMetadata) -> None:
        cv2.imshow(_WIN_TITLE, frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            session.close()

    @session.on_data()
    def on_data(data: dict[str, Any], metadata: VideoMetadata) -> None:
        print(f"Frame {metadata.frame_id}: {data}")

    try:
        session.run()
    finally:
        cv2.destroyAllWindows()


def _bgr_from_output_field(field_val: Any) -> np.ndarray | None:
    if field_val is None:
        return None
    if isinstance(field_val, dict) and "value" in field_val:
        raw_b64 = field_val["value"]
    elif isinstance(field_val, str):
        raw_b64 = field_val
    else:
        return None
    if not isinstance(raw_b64, str):
        return None
    buf = np.frombuffer(base64.b64decode(raw_b64), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img


def run_video_file(
    settings: Settings,
    video_path: Path,
    output_path: Path,
    video_output_field: str,
) -> None:
    out_abs = output_path.resolve()
    print(
        f"Video masuk: {video_path.resolve()}\n"
        f"Video keluar (lokal): {out_abs}\n"
        "(Proses upload + inferensi bisa memakan waktu; file ditulis setelah selesai.)",
        flush=True,
    )
    client = make_webrtc_client(settings)
    source = VideoFileSource(
        str(video_path.resolve()),
        realtime_processing=False,
    )
    config = stream_config_for_video_file(settings)

    session = client.webrtc.stream(
        source=source,
        workflow=settings.workflow,
        workspace=settings.workspace,
        image_input=settings.image_input,
        config=config,
    )

    frames: list[tuple[float, int, np.ndarray]] = []

    @session.on_data()
    def on_data(data: dict[str, Any], metadata: VideoMetadata) -> None:
        if video_output_field and video_output_field in data:
            ts_ms = 0.0
            if metadata.pts is not None and metadata.time_base is not None:
                ts_ms = (
                    float(metadata.pts)
                    * float(metadata.time_base)
                    * 1000.0
                )
            img = _bgr_from_output_field(data[video_output_field])
            if img is not None:
                frames.append((ts_ms, metadata.frame_id, img))
                print(f"Processed frame {metadata.frame_id}")
            else:
                print(
                    f"Processed frame {metadata.frame_id} (decode gagal)"
                )
        else:
            print(f"Processed frame {metadata.frame_id} (data only)")

    session.run()

    if not video_output_field or len(frames) == 0:
        if video_output_field:
            print("Tidak ada frame video yang terkumpul.")
        return

    frames.sort(key=lambda x: x[1])
    if len(frames) > 1 and (frames[-1][0] - frames[0][0]) > 0:
        fps = (len(frames) - 1) / ((frames[-1][0] - frames[0][0]) / 1000.0)
    else:
        fps = 30.0
    h, w = frames[0][2].shape[:2]
    out = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (w, h),
    )
    for _, _, frame in frames:
        out.write(frame)
    out.release()
    print(f"Selesai: {len(frames)} frame pada {fps:.1f} FPS -> {out_abs}")


def run_rtsp(settings: Settings, rtsp_url: str) -> None:
    print(
        "RTSP: jendela OpenCV — Alt+Tab jika tidak di depan. Tekan q untuk keluar.",
        flush=True,
    )
    _prepare_preview_window(1280, 720)
    client = make_webrtc_client(settings)
    source = RTSPSource(rtsp_url)
    config = stream_config_for_live_view(settings)

    session = client.webrtc.stream(
        source=source,
        workflow=settings.workflow,
        workspace=settings.workspace,
        image_input=settings.image_input,
        config=config,
    )

    @session.on_frame
    def show_frame(frame: np.ndarray, _metadata: VideoMetadata) -> None:
        cv2.imshow(_WIN_TITLE, frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            session.close()

    @session.on_data()
    def on_data(data: dict[str, Any], metadata: VideoMetadata) -> None:
        print(f"Frame {metadata.frame_id}: {data}")

    try:
        session.run()
    finally:
        cv2.destroyAllWindows()
