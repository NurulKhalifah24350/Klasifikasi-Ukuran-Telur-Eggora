# EGGORA — Klasifikasi Ukuran Telur

EGGORA adalah aplikasi web untuk mendeteksi dan mengklasifikasikan ukuran telur menggunakan pengolahan citra digital dan machine learning.

## Fitur
- Deteksi telur menggunakan YOLO.
- Pemindaian melalui kamera dan upload gambar.
- Klasifikasi ukuran telur.
- Estimasi diameter menggunakan marker ArUco 5 cm.
- Penyimpanan riwayat menggunakan SQLite.

## Teknologi
Python, Flask, YOLO Ultralytics, OpenCV, NumPy, SQLite, HTML, CSS, dan JavaScript.

## Menjalankan Aplikasi
1. Buat virtual environment: `py -m venv .venv`
2. Instal dependensi: `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`
3. Jalankan: `.\.venv\Scripts\python.exe app_flask.py`
4. Buka `https://127.0.0.1:5000`

File model harus tersedia di folder `models/`. Aplikasi membuat sertifikat HTTPS lokal secara otomatis.

## Dokumentasi
Panduan instalasi, pengolahan citra digital, dan struktur proyek tersedia di folder `docs/`.
