"""UI web sederhana: unggah gambar, jalankan workflow HTTP, tampilkan JSON."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import streamlit as st

from roboflow_app.clients import configure_numpy_visualization, make_http_client
from roboflow_app.config import get_settings, require_api_key
from roboflow_app.workflow_io import first_visualization_bgr

st.set_page_config(page_title="Roboflow Workflow", layout="wide")
st.title("Roboflow workflow (gambar)")

settings = get_settings()
try:
    require_api_key(settings)
except SystemExit as e:
    st.error(str(e))
    st.stop()

upload = st.file_uploader("Unggah gambar", type=["jpg", "jpeg", "png", "webp", "bmp"])
use_cache = st.checkbox("Gunakan cache", value=True)

if upload and st.button("Jalankan workflow"):
    suffix = Path(upload.name).suffix or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(upload.getbuffer())
        tmp_path = Path(tmp.name)

    try:
        client = make_http_client(settings)
        configure_numpy_visualization(client)
        with st.spinner("Memanggil API…"):
            result = client.run_workflow(
                workspace_name=settings.workspace,
                workflow_id=settings.workflow,
                images={settings.image_input: str(tmp_path)},
                parameters={"confidence": settings.confidence},
                use_cache=use_cache,
            )
        vis = first_visualization_bgr(result)
        if vis is not None:
            _name, bgr = vis
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            st.subheader("Pratinjau ber-anotasi")
            st.image(rgb, use_container_width=True)
        st.subheader("Hasil (JSON)")
        st.json(result)
        st.download_button(
            "Unduh JSON",
            data=json.dumps(result, indent=2, default=str).encode("utf-8"),
            file_name="workflow_result.json",
            mime="application/json",
        )
    finally:
        tmp_path.unlink(missing_ok=True)

st.caption(
    f"Workspace: {settings.workspace} · Workflow: {settings.workflow} · "
    f"Input gambar: {settings.image_input}"
)
