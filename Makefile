# Catatan Windows: paket npm `make` menjalankan recipe lewat cmd.exe dan tidak
# memahami $(PY). Gunakan perintah `python` di bawah (aktifkan venv dulu) atau
# `npm run webcam` / lihat package.json.

.PHONY: install image webcam video rtsp ui export-yolo export-yolo-batch export-yolo-resume export-yolo-batch-resume
OUT ?= output.mp4
# Folder gambar untuk export YOLO batch (rekursif). Contoh: make export-yolo-batch YOLO_DIR=data/foto
YOLO_DIR ?= images

install:
	python -m pip install -U pip
	python -m pip install -r requirements.txt

image:
	python -m roboflow_app image "$(IMG)"

webcam:
	python -m roboflow_app webcam

video:
	python -m roboflow_app video "$(FILE)" -o "$(OUT)"

rtsp:
	python -m roboflow_app rtsp "$(URL)"

ui:
	python -m streamlit run streamlit_app.py

# export-yolo dan export-yolo-batch sama: inferensi semua gambar di YOLO_DIR → dataset (images/ + labels/).
export-yolo export-yolo-batch:
	python -m roboflow_app export-yolo "$(YOLO_DIR)"

export-yolo-resume export-yolo-batch-resume:
	python -m roboflow_app export-yolo "$(YOLO_DIR)" --skip-existing
