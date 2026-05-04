"""Ekstraksi gambar hasil workflow (BGR) dari struktur output yang sudah didekode."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np


def iter_bgr_image_arrays(obj: Any, prefix: str = "") -> Iterator[tuple[str, np.ndarray]]:
    """Cari array numpy yang tampak seperti gambar BGR/RGB (H,W,3)."""
    if isinstance(obj, np.ndarray) and obj.ndim == 3 and obj.shape[2] in (3, 4):
        name = prefix or "output"
        yield (name, obj)
        return
    if isinstance(obj, dict):
        for key, val in obj.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            yield from iter_bgr_image_arrays(val, path)
    elif isinstance(obj, list):
        for i, val in enumerate(obj):
            path = f"{prefix}[{i}]" if prefix else f"[{i}]"
            yield from iter_bgr_image_arrays(val, path)


def first_visualization_bgr(result: list[dict[str, Any]]) -> tuple[str, np.ndarray] | None:
    """Ambil gambar pertama dari daftar output workflow."""
    for block in result:
        for name, arr in iter_bgr_image_arrays(block):
            return (name, arr)
    return None
