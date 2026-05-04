"""Antarmuka baris perintah (Typer)."""

from __future__ import annotations

from pathlib import Path

import typer

from roboflow_app.config import get_settings
from roboflow_app.runners import (
    run_export_yolo_folder,
    run_image,
    run_rtsp,
    run_video_file,
    run_webcam,
)

app = typer.Typer(
    no_args_is_help=True,
    help="Workflow Roboflow: gambar, webcam, video, RTSP.",
)


@app.command("image")
def cmd_image(
    path: Path = typer.Argument(
        ...,
        exists=True,
        readable=True,
        help="Path ke file gambar.",
    ),
    use_cache: bool = typer.Option(
        True,
        help="Aktifkan cache server untuk permintaan berulang.",
    ),
    annotate: Path | None = typer.Option(
        None,
        "--annotate",
        "-a",
        help="Path simpan gambar ber-anotasi (default: <nama>_annotated.<ekstensi>).",
    ),
    json_only: bool = typer.Option(
        False,
        "--json-only",
        help="Hanya cetak JSON ringkas; jangan simpan pratinjau / dataset.",
    ),
    dataset_out: Path | None = typer.Option(
        None,
        "--dataset-out",
        "-d",
        help="Root folder dataset (images/ + labels/). Default dari env atau output/.",
    ),
    no_dataset: bool = typer.Option(
        False,
        "--no-dataset",
        help="Jangan salin gambar / tulis label YOLO ke folder dataset.",
    ),
) -> None:
    """Jalankan workflow pada satu gambar (HTTP run_workflow)."""
    run_image(
        get_settings(),
        path,
        use_cache=use_cache,
        annotate_path=annotate,
        json_only=json_only,
        dataset_root=dataset_out,
        no_dataset=no_dataset,
    )


@app.command("export-yolo")
def cmd_export_yolo(
    folder: Path = typer.Argument(
        ...,
        exists=True,
        file_okay=False,
        readable=True,
        help="Folder berisi gambar (rekursif).",
    ),
    dataset_out: Path | None = typer.Option(
        None,
        "--dataset-out",
        "-d",
        help="Root dataset (images/ + labels/). Default: env atau output/.",
    ),
    use_cache: bool = typer.Option(
        True,
        help="Gunakan cache server antar file.",
    ),
    continue_on_error: bool = typer.Option(
        True,
        "--continue-on-error/--fail-fast",
        help="Lanjut jika satu file gagal (default) atau henti di error pertama.",
    ),
    skip_existing: bool = typer.Option(
        False,
        "--skip-existing",
        help=(
            "Lewati inferensi jika salinan gambar + label .txt untuk file itu "
            "sudah ada di folder dataset (cocok untuk melanjutkan batch)."
        ),
    ),
) -> None:
    """Batch: inferensi semua gambar di folder; salin ke images/ + label .txt."""
    run_export_yolo_folder(
        get_settings(),
        folder,
        dataset_out,
        use_cache=use_cache,
        continue_on_error=continue_on_error,
        skip_existing=skip_existing,
    )


@app.command("webcam")
def cmd_webcam(
    width: int = typer.Option(1280, help="Lebar tangkapan webcam."),
    height: int = typer.Option(720, help="Tinggi tangkapan webcam."),
    device: int = typer.Option(0, help="Indeks perangkat kamera (0 = default)."),
) -> None:
    """Stream webcam lewat WebRTC; tutup jendela dengan tombol q."""
    run_webcam(get_settings(), width=width, height=height, device_id=device)


@app.command("video")
def cmd_video(
    path: Path = typer.Argument(
        ...,
        exists=True,
        readable=True,
        help="Path ke file video.",
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        "-o",
        help=(
            "File MP4 hasil visualisasi. Default: di folder yang sama dengan "
            "input, nama <nama>_workflow_output.mp4"
        ),
    ),
    visualization_key: str = typer.Option(
        "visualization",
        help="Nama field output workflow yang berisi gambar (base64).",
    ),
) -> None:
    """Unggah file video, kumpulkan frame visualisasi, tulis MP4."""
    out = output or path.with_name(f"{path.stem}_workflow_output.mp4")
    run_video_file(
        get_settings(),
        path,
        out,
        video_output_field=visualization_key,
    )


@app.command("rtsp")
def cmd_rtsp(
    url: str = typer.Argument(
        ...,
        help="URL RTSP, mis. rtsp://demo.roboflow.com:8554",
    ),
) -> None:
    """Stream RTSP ke workflow lewat WebRTC; tutup dengan q."""
    run_rtsp(get_settings(), url)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
