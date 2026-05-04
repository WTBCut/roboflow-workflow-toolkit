"""Ekstrak prediksi workflow → baris label format YOLO (detect)."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import yaml


def extract_predictions_block(
    workflow_outputs: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Ambil blok inner predictions (image + list predictions) dari run_workflow."""
    if not workflow_outputs:
        return None
    first = workflow_outputs[0]
    inner = first.get("predictions")
    if isinstance(inner, dict) and "predictions" in inner:
        return inner
    return None


def predictions_to_yolo_lines(
    block: dict[str, Any],
) -> tuple[list[str], dict[int, str]]:
    """Satu baris per deteksi YOLO: class_id xc yc w h (0–1) + map class_id→nama."""
    img_meta = block.get("image") or {}
    w_px = float(img_meta.get("width", 0) or 0)
    h_px = float(img_meta.get("height", 0) or 0)
    id_to_name: dict[int, str] = {}
    lines: list[str] = []
    if w_px <= 0 or h_px <= 0:
        return lines, id_to_name
    for p in block.get("predictions") or []:
        if not isinstance(p, dict):
            continue
        cid = int(p.get("class_id", 0))
        cls = str(p.get("class", ""))
        id_to_name[cid] = cls
        xc = float(p["x"]) / w_px
        yc = float(p["y"]) / h_px
        wn = float(p["width"]) / w_px
        hn = float(p["height"]) / h_px
        lines.append(
            f"{cid} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}"
        )
    return lines, id_to_name


def dataset_paths_for_image(
    image_path: Path,
    scan_root: Path,
    dataset_root: Path,
) -> tuple[Path, Path]:
    """Path salinan gambar dan .txt; relatif dipertahankan terhadap scan_root."""
    try:
        rel = image_path.resolve().relative_to(scan_root.resolve())
    except ValueError:
        rel = Path(image_path.name)
    dest_image = dataset_root / "images" / rel
    dest_label = dataset_root / "labels" / rel.with_suffix(".txt")
    return dest_image, dest_label


def copy_image_write_label(
    image_path: Path,
    dest_image: Path,
    dest_label: Path,
    lines: list[str],
) -> None:
    dest_image.parent.mkdir(parents=True, exist_ok=True)
    dest_label.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image_path, dest_image)
    text = "\n".join(lines)
    if lines:
        text += "\n"
    dest_label.write_text(text, encoding="utf-8")


def merge_data_yaml(
    dataset_root: Path,
    new_id_to_name: dict[int, str],
) -> None:
    """Tulis/merge data.yaml dengan nc dan names terurut."""
    path = dataset_root / "data.yaml"
    existing: dict[int, str] = {}
    if path.is_file():
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            names_list = raw.get("names")
            if isinstance(names_list, list):
                for i, n in enumerate(names_list):
                    if isinstance(n, str):
                        existing[i] = n
        except (yaml.YAMLError, OSError):
            pass
    merged = {**existing, **new_id_to_name}
    if not merged:
        nc = 0
        names: list[str] = []
    else:
        nc = max(merged) + 1
        names = [merged.get(i, f"class_{i}") for i in range(nc)]
    payload = {
        "train": "images",
        "nc": nc,
        "names": names,
    }
    path.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
