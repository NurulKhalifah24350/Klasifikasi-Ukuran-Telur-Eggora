# Pengolahan Citra Digital (PCD)

Dalam proyek ini, PCD adalah tahapan untuk mengubah gambar kamera/foto menjadi masukan yang dapat dianalisis, menemukan objek, memeriksa bentuknya, mengukur skala bila tersedia, lalu menampilkan hasil. Deteksi YOLO adalah model deep learning; operasi PCD klasik di bawah mendukung alur tersebut, bukan menggantikan model.

## A. Alur Scan dan Unggah pada Aplikasi Web

1. **Akuisisi citra**
   - Gambar diperoleh dari unggahan atau frame video kamera.
   - Frame kamera dikecilkan agar sisi lebarnya maksimal sekitar 640 piksel sebelum dikirim.

2. **Dekode dan representasi warna**
   - Pillow membaca berkas gambar dan mengubahnya menjadi RGB.
   - NumPy menyediakan array piksel untuk OpenCV dan analisis lanjutan.
   - OpenCV mengubah RGB ke grayscale saat menghitung threshold atau mencari marker.

3. **Deteksi dan klasifikasi objek dengan YOLO**
   - Bobot `models/best.pt` menghasilkan kelas, confidence, dan koordinat bounding box.
   - Prediksi utama memakai confidence minimum `0.10`, IoU `0.7`, dan maksimal 300 objek. Jika tidak ada telur yang lolos, aplikasi mencoba augmentasi; kandidat ber-confidence rendah dikonfirmasi kembali pada resolusi 960 dengan confidence `0.15`.
   - Kelas yang dipakai model: Ekstra Besar, Jumbo, Besar, Sedang, dan Kecil.

4. **Penyaringan kandidat**
   - Ambang confidence pasca-prediksi sama dengan ambang YOLO (`0.10`) agar kandidat tidak hilang karena batas yang berbeda.
   - IoU dihitung untuk menyaring box duplikat yang sangat bertumpang tindih; ambang duplikatnya `0.85`.
   - Pemeriksaan heuristik bentuk/permukaan tambahan dinonaktifkan secara default karena segmentasi sederhana dapat menolak telur berwarna terang atau berlatar serupa.
   - Visualisasi memakai box YOLO asli dengan margin kecil agar tepi telur tidak terpotong. Penyempitan box berbasis threshold grayscale dan kontur hanya dipakai untuk estimasi ukuran, bukan untuk menggambar hasil.
   - Kandidat yang lolos diberi kotak dan label pada gambar hasil.

5. **Estimasi diameter dan kalibrasi skala**
   - Sistem mencoba mencari marker ArUco dari dictionary `DICT_4X4_50`.
   - Aplikasi mengasumsikan panjang sisi marker 5 cm; skala piksel-per-cm berasal dari panjang sisi marker dalam piksel dibagi 5.
   - Tanpa marker dengan skala valid, kolom diameter pada detail deteksi disembunyikan. Aplikasi tidak menampilkan ukuran relatif dalam piksel sebagai diameter.
   - Dengan marker, diameter piksel dari kontur convex hull dikonversi ke cm memakai piksel-per-cm. Tanpa marker, aplikasi tidak mengklaim ukuran fisik dalam cm.

6. **Visualisasi hasil**
   - OpenCV menggambar kotak dan label; Pillow menyimpan hasil.
   - Halaman web memperbarui ringkasan jumlah/kategori serta tabel kelas dan confidence.

## B. Jalur Pengukuran Batch di `measurement.py`

Skrip batch mempunyai proses segmentasi lebih eksplisit dan berbeda dari validasi ringkas aplikasi web:

1. Membaca foto dari `pribadi/multi telur/` menggunakan OpenCV.
2. Mendeteksi marker `DICT_4X4_50`, memeriksa panjang dan bentuk sisi marker, lalu memakai rata-rata panjang sisi sebagai skala. Ukuran fisik marker ditetapkan 5 cm.
3. Memotong ROI dari bounding box YOLO dan menolak ROI yang terpotong tepi gambar.
4. Menjalankan **GrabCut** untuk memisahkan foreground dan background telur.
5. Mengambil kontur eksternal terbesar, membuat convex hull, lalu mencari pasangan titik terjauh sebagai diameter piksel.
6. Menghitung diameter cm jika marker valid, dan menyimpan status `MEASURED` atau `NEEDS_REVIEW` beserta alasan audit.
7. Menulis CSV ke `measurement/measurements.csv` dan gambar debug ke `measurement_debug/`.

## Rumus Skala

Jika sisi marker fisik diketahui 5 cm dan sisi marker terdeteksi sebesar $s$ piksel:

$$
\text{piksel per cm} = \frac{s}{5}
$$

Untuk diameter telur sebesar $d$ piksel:

$$
\text{diameter telur (cm)} = \frac{d}{\text{piksel per cm}}
$$

Kalibrasi ini mengurangi pengaruh jarak kamera hanya jika marker dan telur berada pada bidang/jarak yang sama. Perspektif miring, marker terhalang, blur, pencahayaan buruk, atau salah asumsi ukuran marker dapat menghasilkan ukuran yang keliru.

## Batas Interpretasi

- Nama kelas adalah prediksi model terlatih, bukan hasil pengukuran diameter yang otomatis diverifikasi standar industri.
- Penyaringan kontur berbasis threshold bergantung pada kontras telur terhadap latar belakang; warna dan pencahayaan dapat mengubah hasil.
- Bounding box bukan segmentasi piksel yang sempurna.
- Tanpa referensi ukuran fisik dalam gambar, satu foto saja tidak cukup untuk menghitung diameter absolut secara konsisten pada jarak kamera berbeda.
- Aplikasi web dan skrip batch tidak sepenuhnya identik: skrip batch memakai GrabCut dan membuat audit CSV, sedangkan aplikasi web memberi hasil untuk interaksi langsung.