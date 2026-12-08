# Struktur Folder Proyek

Dokumen ini menjelaskan struktur proyek yang aktif di workspace.

## File Utama

| Path | Fungsi |
|---|---|
| `app_flask.py` | Aplikasi web Flask: memuat model, menerima unggahan dan frame kamera, menganalisis gambar, membuat anotasi, serta menyiapkan sertifikat HTTPS lokal. |
| `measurement.py` | Program batch terpisah untuk menganalisis foto dalam folder, mendeteksi marker ArUco, mensegmentasi telur, dan menyimpan hasil audit ke CSV. |
| `requirements.txt` | Daftar dependensi Python untuk aplikasi. |
| `templates/index.html` | Template halaman kamera, unggah gambar, hasil klasifikasi, dan tabel detail. |
| `static/styles.css` | Gaya visual halaman web. |
| `models/best.pt` | Bobot model YOLO yang digunakan untuk mendeteksi dan mengklasifikasikan telur. |
| `README.md` | Ringkasan proyek dan tautan ke dokumentasi. |

## Folder

| Folder | Fungsi |
|---|---|
| `models/` | Menyimpan bobot model terlatih. |
| `templates/` | Template HTML yang dirender Flask. |
| `static/` | CSS, aset web, dan gambar hasil yang disimpan oleh mode unggah. |
| `uploads/` | Gambar unggahan yang diterima aplikasi; dapat berisi file sementara/hasil penggunaan. |
| `pribadi/multi telur/` | Kumpulan gambar masukan default yang diproses oleh `measurement.py`. |
| `pribadi/single telur/` | Kumpulan gambar telur tunggal untuk data/proyek. Folder ini tidak dipakai sebagai masukan default skrip batch saat ini. |
| `roboflow/` | Konfigurasi dan dataset berlabel untuk pelatihan/evaluasi model. `roboflow/raw/` memiliki pembagian train, valid, dan test. |
| `measurement/` | Lokasi keluaran CSV `measurements.csv` dari `measurement.py`. |
| `measurement_debug/` | Gambar pratinjau beranotasi untuk audit hasil skrip batch. |
| `tests/` | Tes regresi untuk validasi kandidat telur dan bounding box. |
| `docs/` | `README_MENJALANKAN.md`, `README_STRUKTUR.md`, dan `README_PCD.md`. |
| `tools/` | Skrip bantu pemeriksaan model, eksperimen, dan persiapan dataset. Jalur proyek dihitung relatif terhadap folder skrip. |
| Folder dataset/eksperimen | Dipertahankan di root proyek agar path konfigurasi dan referensi dataset yang ada tidak berubah; tidak diperlukan untuk menjalankan web app. |
| `.venv/` | Lingkungan Python virtual lokal; biasanya tidak perlu dibagikan bersama source. |
| `__pycache__/` | Cache bytecode Python yang dibuat otomatis. |

## Berkas yang Dibuat Saat Aplikasi Berjalan

- `cert.pem` dan `key.pem`: sertifikat serta private key HTTPS lokal. Jangan membagikan `key.pem` atau memasukkannya ke repositori publik.
- `static/results/`: hasil anotasi dari unggahan web.
- `uploads/`: salinan berkas unggahan.
- `measurement/measurements.csv` dan `measurement_debug/`: hasil saat menjalankan skrip pengukuran batch.

## Perbedaan Dua Jalur Analisis

`app_flask.py` melayani scan kamera dan unggah gambar melalui browser. `measurement.py` bukan endpoint web; skrip tersebut memproses satu per satu gambar di `pribadi/multi telur/` dan menulis audit terstruktur ke CSV. Penjelasan cara menjalankan keduanya tersedia di [README_MENJALANKAN.md](README_MENJALANKAN.md).