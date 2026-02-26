# Cauliflower Disease Classifier

Aplikasi web untuk klasifikasi penyakit daun kembang kol menggunakan deep learning (EfficientNetV2S / MobileNetV2).

## Prasyarat

- Python 3.11
- virtualenv

## Instalasi

1. Buat virtual environment dengan Python 3.11:

```bash
python3.11 -m venv .venv311
source .venv311/bin/activate
```

2. Install dependencies:

```bash
pip install streamlit numpy Pillow tensorflow-macos tensorflow-metal
```

> Catatan: `tensorflow-macos` dan `tensorflow-metal` khusus untuk Mac Apple Silicon (M1/M2/M3). Untuk Intel Mac atau Windows/Linux, ganti dengan `tensorflow`.

## Menjalankan Aplikasi

Pastikan file model (`.keras` atau `.h5`) berada di folder yang sama dengan `app.py`, lalu jalankan:

```bash
streamlit run app.py
```

Aplikasi akan terbuka di browser secara otomatis di `http://localhost:8501`.

## Konfigurasi Sidebar

| Parameter      | Keterangan                                                         |
| -------------- | ------------------------------------------------------------------ |
| Pilih Model    | Pilih file `.keras` atau `.h5` yang akan digunakan                 |
| Image Size     | Sesuaikan dengan ukuran yang digunakan saat training               |
| Rescale 1./255 | Aktifkan untuk MobileNetV2/Pure CNN. Matikan untuk EfficientNetV2S |

## Model yang Tersedia

| File                                      | Arsitektur      | Rescale | Image Size           |
| ----------------------------------------- | --------------- | ------- | -------------------- |
| `cauliflower_efficientnetv2s_model.keras` | EfficientNetV2S | Off     | 384x384 atau 224x224 |
| `cauliflower_mobilenetv2_model.keras`     | MobileNetV2     | On      | 224x224              |
| `cauliflower_pure_cnn_model.keras`        | Pure CNN        | On      | 224x224              |

## Kelas yang Dideteksi

- Healthy
- Black Rot
- Insect Hole

## Struktur Folder

```
cauliflower-disease/
├── app.py
├── requirements.txt
├── cauliflower_efficientnetv2s_model.keras
├── cauliflower_mobilenetv2_model.keras
├── cauliflower_cnn_pipeline.ipynb
├── cauliflower_pure_cnn_pipeline.ipynb
└── cauliflower_efficientnetv2s_pipeline.ipynb
```
