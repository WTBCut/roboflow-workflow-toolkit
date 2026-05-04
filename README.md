# Roboflow workflow — CLI & UI



Proyek ini menjalankan workflow Roboflow lewat **Inference SDK**: satu gambar (HTTP), serta webcam / file video / RTSP (WebRTC). Kredensial hanya lewat **variabel lingkungan**; jangan menaruh API key di repositori.



## Prasyarat



- Python 3.10+

- **Aktifkan virtualenv** sebelum `make` / `npm run`, agar perintah `python` mengarah ke interpreter yang sudah berisi dependensi.



## Setup



1. Buat virtualenv (disarankan):



   ```text

   python -m venv .venv

   .venv\Scripts\activate

   ```



2. Instal dependensi:



   ```text

   pip install -r requirements.txt

   ```



   Atau `make install` (lihat Makefile).



3. Salin `.env.example` ke `.env` dan isi `ROBOFLOW_API_KEY`. Jika kunci pernah tertulis di tempat publik, **rotasi kunci** di akun Roboflow.



Variabel opsional lainnya ada di `.env.example` (workspace, nama workflow, `confidence`, plan WebRTC, region, timeout, **`ROBOFLOW_DATASET_OUT`** untuk root `images/` + `labels/`).



## Perintah CLI



Dari folder proyek dengan venv aktif:



```text

python -m roboflow_app --help

python -m roboflow_app image path\ke\gambar.jpg

python -m roboflow_app image path\ke\gambar.jpg --json-only

python -m roboflow_app image path\ke\gambar.jpg --annotate hasil.jpg

python -m roboflow_app webcam

python -m roboflow_app webcam --device 1

python -m roboflow_app video path\ke\video.mp4 -o output.mp4

python -m roboflow_app rtsp "rtsp://demo.roboflow.com:8554"

```



- **image**: pratinjau **`<nama>_annotated.<ekstensi>`** (jika ada); JSON di terminal. **Otomatis** juga menulis dataset YOLO di **`ROBOFLOW_DATASET_OUT`** (default `output/`): `output/images/` = salinan gambar asli, `output/labels/` = file `.txt` (satu baris per kotak: `class_id xc yc w h` ternormalisasi). `--dataset-out` mengganti folder root; `--no-dataset` menonaktifkan; `--json-only` melewati pratinjau dan dataset.

- **export-yolo**: batch semua gambar di sebuah folder (rekursif); detail langkah dan kegunaan ada di bagian [Export YOLO batch (langkah demi langkah)](#export-yolo-batch-langkah-demi-langkah).

- **Glob `*.jpg`**: di PowerShell/cmd, `python -m roboflow_app image images\*.jpg` **tidak** mengembang wildcard ke banyak file. Gunakan **`export-yolo images`**, atau di PowerShell: `Get-ChildItem images\*.jpg | ForEach-Object { python -m roboflow_app image $_.FullName }`.

- **webcam** / **rtsp**: jendela OpenCV; tekan **q** untuk keluar. Di Windows, webcam memakai **DirectShow** (`CAP_DSHOW`) otomatis untuk mengurangi error MSMF.

- **video**: WebRTC + unggah file; keluaran default `output.mp4`.



## Export YOLO batch (langkah demi langkah)



### Kegunaan



Perintah **`export-yolo`** memproses **banyak file gambar sekaligus** (folder dijelajahi **rekursif**): setiap file dijalankan lewat workflow Roboflow yang sama seperti **`image`**, lalu hasilnya disusun sebagai **dataset format YOLO** di disk:



- **`images/`** — salinan gambar sumber (nama file aman untuk training).

- **`labels/`** — satu file **`.txt`** per gambar; tiap baris = satu kotak: `class_id xc yc w h` (pusat & lebar/tinggi **ternormalisasi** 0–1).



**Kapan dipakai?** Menyiapkan data untuk **training lokal** (mis. Ultralytics YOLO), arsip label otomatis, atau menyamakan pipeline dengan inferensi satu gambar tanpa mengetik ratusan perintah `image`. Output root dataset mengikuti **`ROBOFLOW_DATASET_OUT`** di `.env` (default **`output/`**), kecuali Anda menimpa dengan opsi **`-d` / `--dataset-out`**.



### Langkah demi langkah



1. **Selesaikan setup** sesuai bagian [Setup](#setup): venv aktif, dependensi terpasang, file **`.env`** berisi `ROBOFLOW_API_KEY` (dan variabel workflow jika perlu).

2. **Siapkan folder berisi gambar** (mis. `images\` di root proyek). Format umum didukung OpenCV (JPEG, PNG, dll.). Subfolder ikut diproses karena pencarian **rekursif**.

3. **(Opsional)** Tentukan di mana dataset akan ditulis:

   - lewat **`.env`**: `ROBOFLOW_DATASET_OUT=path\ke\dataset`, atau

   - sekali jalan: `python -m roboflow_app export-yolo path\folder_gambar -d path\dataset_keluaran`.

4. **Jalankan batch** dari folder proyek (venv aktif):



   ```text

   python -m roboflow_app export-yolo path\ke\folder_gambar

   ```



   Contoh jika gambar ada di subfolder `images`:



   ```text

   python -m roboflow_app export-yolo images

   ```



5. **Periksa hasil** di root dataset (`output\` secara default): folder **`images`**, **`labels`**, dan berkas **`data.yaml`** (daftar nama kelas + path relatif; diperbarui tiap inferensi dan di akhir batch). Pastikan jumlah pasangan gambar–label sesuai ekspektasi.

6. **(Opsional) Lanjutkan batch yang terputus** — agar file yang **sudah** punya pasangan di dataset **tidak** diinferensi ulang:



   ```text

   python -m roboflow_app export-yolo images --skip-existing

   ```



   Defaultnya inferensi **dilanjutkan** walau satu file gagal (`--continue-on-error`); untuk berhenti di error pertama: `python -m roboflow_app export-yolo images --fail-fast`.



### Makefile (GNU Make)



Dengan **GNU Make** (Git Bash / WSL) dan venv aktif, folder input default adalah **`images`**. Ganti dengan variabel **`YOLO_DIR`**:



```text

make export-yolo-batch

make export-yolo-batch YOLO_DIR=data\foto_raw

make export-yolo-batch-resume YOLO_DIR=images

```



`export-yolo-batch` setara CLI **`export-yolo`**; `export-yolo-batch-resume` menambahkan **`--skip-existing`**. Target **`export-yolo`** / **`export-yolo-resume`** memanggil perintah yang sama (lihat Makefile).



## Makefile vs npm `make` (Windows)



- **GNU Make** (Git Bash / WSL): Makefile memakai perintah `python` polos; pastikan venv sudah diaktifkan.

- **Paket npm `make`**: menjalankan recipe lewat **cmd.exe** dan **tidak** mendukung sintaks `$(VAR)` seperti GNU Make, sehingga error `'$' is not recognized` muncul. Gunakan salah satu:

  - `python -m roboflow_app webcam` dari PowerShell dengan venv aktif, atau

  - **`npm run webcam`** (lihat `package.json`; untuk gambar: `npm run image -- photo.jpg`).



## Makefile (ringkas)



| Target    | Contoh |

|-----------|--------|

| `install` | `make install` |

| `image`   | `make image IMG=photo.jpg` |

| `webcam`  | `make webcam` |

| `video`   | `make video FILE=in.mp4 OUT=out.mp4` |

| `rtsp`    | `make rtsp URL=rtsp://...` |

| `ui` | `make ui` |

| `export-yolo` / `export-yolo-batch` | `make export-yolo-batch` atau `YOLO_DIR=data\foto make export-yolo-batch` |

| `export-yolo-resume` / `export-yolo-batch-resume` | `make export-yolo-batch-resume` (tambah `--skip-existing`) |



## UI web (Streamlit)



```text

python -m streamlit run streamlit_app.py

```



Unggah satu gambar: pratinjau ber-anotasi (jika ada) + JSON hasil workflow.



## Di mana hasilnya? (gambar / video / dashboard)

- **Gambar (`image`)**: file **lokal** di folder yang sama dengan foto asli, nama `namafile_annotated.ext` (atau path `--annotate`). JSON di **terminal**. Ini **bukan** unggah otomatis ke dataset; biasanya juga **tidak** tercatat di dashboard seperti upload manual, kecuali fitur Roboflow lain yang memang merekam run.
- **Video (`video`)**: default **`nama_video_workflow_output.mp4`** di folder yang sama dengan input. Contoh: `python -m roboflow_app video "video\2026-04-14_14-27-04.mp4"` atau `-o "video\hasil.mp4"`.
- **Webcam / RTSP**: hasil **live** di jendela OpenCV + log terminal (tidak disimpan otomatis).

## Catatan

- Mode WebRTC membutuhkan `inference-sdk[webrtc]` (ada di `requirements.txt`).
- `cv2.imshow` tidak cocok untuk server tanpa display; gunakan mode `image`, `video`, atau Streamlit.
- Kuota dan plan GPU (`webrtc-gpu-*`) mengikuti akun Roboflow Anda.


