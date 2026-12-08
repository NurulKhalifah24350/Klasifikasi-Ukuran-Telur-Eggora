# Cara Menjalankan Sistem

Panduan ini ditujukan untuk Windows PowerShell. Jalankan perintah dari folder proyek yang berisi `app_flask.py`.

## 1. Siapkan Lingkungan

Pastikan Python tersedia, lalu buka PowerShell di folder proyek.

Buat virtual environment jika belum ada, lalu pasang dependensi:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Jika folder `.venv` sudah tersedia dan berfungsi, pembuatan ulang environment tidak diperlukan.

## 2. Jalankan Aplikasi Web

Pastikan file model `models\best.pt` tersedia, lalu jalankan:

```powershell
.\.venv\Scripts\python.exe app_flask.py
```

Buka alamat lokal yang ditampilkan Flask, umumnya `https://127.0.0.1:5000`. Sertifikat yang dibuat aplikasi bersifat self-signed, sehingga browser dapat menampilkan peringatan keamanan sebelum halaman dibuka.

Untuk mencoba kamera ponsel:

1. Hubungkan ponsel dan komputer ke jaringan Wi-Fi yang sama.
2. Cari alamat IPv4 komputer dengan `ipconfig`.
3. Buka `https://ALAMAT-IP-KOMPUTER:5000` dari browser ponsel.
4. Terima peringatan sertifikat lokal jika browser mengizinkannya, lalu berikan izin kamera.
5. Jika tidak dapat tersambung, periksa firewall Windows dan pastikan port 5000 dapat diakses pada jaringan lokal.

Browser ponsel mensyaratkan konteks aman untuk akses kamera. Jika sertifikat lokal tidak dipercaya browser, kamera mungkin tetap diblokir meskipun halaman dapat dibuka. Jangan bagikan file `key.pem`.

## 3. Gunakan Fitur

- **Scan kamera:** pilih tab scan, aktifkan kamera, lalu sistem mengirim frame secara berkala untuk dianalisis.
- **Upload gambar:** pilih JPG/PNG lalu kirim untuk menampilkan hasil.
- Hasil menunjukkan gambar beranotasi, jumlah dan kategori telur, kelas, serta confidence.
- Tanpa marker ArUco dengan skala valid, kolom diameter disembunyikan; aplikasi tidak menampilkan diameter relatif dalam piksel.
- Diameter cm dihitung bila marker ArUco yang diasumsikan berukuran 5 cm terdeteksi. Marker dan telur harus berada pada bidang/jarak yang sama agar skala relevan.

## 4. Jalankan Pengukuran Batch (Opsional)

Skrip ini memproses semua gambar yang didukung di `pribadi\multi telur`:

```powershell
.\.venv\Scripts\python.exe measurement.py
```

Hasil audit disimpan di `measurement\measurements.csv`, sedangkan pratinjau debug disimpan di `measurement_debug\`. Baris tanpa marker valid atau tanpa segmentasi yang layak ditandai `NEEDS_REVIEW`.

## 5. Jalankan Tes (Opsional)

```powershell
.\.venv\Scripts\python.exe -m pytest tests
```

Skrip bantu/diagnostik berada di folder `tools\`. Skrip utama aplikasi dan pengukuran batch tetap berada di folder proyek.

## Pemecahan Masalah

- **Model tidak ditemukan:** pastikan `models\best.pt` tersedia.
- **Dependensi gagal di-import:** pasang kembali dependensi dengan interpreter `.venv` dan `requirements.txt`.
- **Kamera tidak tersedia di ponsel:** gunakan alamat HTTPS, jaringan yang sama, izinkan kamera, dan periksa apakah browser mempercayai sertifikat lokal.
- **Diameter tidak muncul:** pastikan marker ArUco `DICT_4X4_50` sisi 5 cm terlihat jelas dan tidak terlalu kecil. Tanpa marker, sistem tidak dapat menghitung ukuran absolut.
- **Port 5000 sudah digunakan:** hentikan proses aplikasi lama atau ubah port pada pemanggilan `app.run` di bagian akhir `app_flask.py`.