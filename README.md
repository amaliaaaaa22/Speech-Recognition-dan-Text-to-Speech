# Pembangunan Aplikasi ASR dan TTS Berbahasa Indonesia

Aplikasi web ini dibuat untuk projek akhir **Pengenalan Ucapan dan Teks ke Ucapan**. Sistem berisi dua modul utama:

- **Automatic Speech Recognition (ASR)** untuk mengenali 10 kata nama bunga: Mawar, Melati, Anggrek, Tulip, Matahari, Teratai, Dahlia, Alamanda, Azalea, dan Lily. Dataset ASR dibuat sendiri dari rekaman/upload lokal, tanpa API pengenalan suara dari luar.
- **Text-to-Speech (TTS)** untuk mengubah teks Bahasa Indonesia menjadi suara dan menyimpan hasilnya sebagai MP3.

## Fitur

- Rekam dataset audio langsung dari mikrofon melalui web.
- Upload beberapa file audio milik kelompok ke dataset label yang dipilih.
- Ekstraksi fitur audio menggunakan **MFCC** dengan `librosa`.
- Training model klasifikasi sederhana menggunakan **SVM RBF** dari `scikit-learn`.
- Inferensi audio mikrofon untuk memprediksi nama bunga.
- Tampilan gambar bunga sesuai hasil prediksi.
- Confidence score dan daftar top prediksi.
- Visualisasi MFCC dari audio yang direkam.
- Integrasi ASR ke TTS otomatis.
- TTS Bahasa Indonesia dengan pilihan suara perempuan/laki-laki.
- Pilihan kecepatan bicara: slow, normal, fast.
- Ekspor audio TTS ke format `.mp3`.

## Teknologi

- Backend: FastAPI
- Frontend: HTML, CSS, JavaScript
- Audio feature extraction: librosa
- Machine learning: scikit-learn
- ASR: dataset lokal buatan sendiri + MFCC + SVM, tidak memakai API ASR eksternal.
- TTS: edge-tts dengan voice Indonesia `id-ID-GadisNeural` dan `id-ID-ArdiNeural`

## Instalasi

Pastikan Python 3.9 atau lebih baru sudah terpasang.

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Menjalankan Aplikasi

```powershell
uvicorn app.main:app --reload
```

Buka browser ke:

```text
http://127.0.0.1:8000
```

## Alur Penggunaan

1. Pilih label bunga pada bagian ASR.
2. Klik **Rekam Sampel**, ucapkan satu kata, lalu klik **Stop Sampel**.
3. Atau klik **Upload Audio** untuk memasukkan rekaman `.wav`, `.mp3`, `.flac`, `.ogg`, atau `.m4a` yang dibuat sendiri.
4. Ulangi untuk semua label bunga. Disarankan 30-50 sampel per label dari beberapa pembicara.
5. Klik **Latih Model** untuk melatih model MFCC + SVM.
6. Klik **Rekam Uji**, ucapkan salah satu nama bunga, lalu klik **Stop Uji**.
7. Aplikasi menampilkan hasil prediksi, confidence score, gambar bunga, top prediksi, dan visualisasi MFCC.
8. Jika **ASR ke TTS** aktif, hasil prediksi langsung dibuat menjadi suara.

## Metode ASR

Audio direkam sebagai WAV dari browser, lalu diproses di backend:

1. Audio dimuat ulang pada sample rate 16 kHz.
2. Bagian hening dipotong menggunakan trimming berbasis desibel.
3. Audio dinormalisasi dan dibatasi pada durasi pendek untuk kata tunggal.
4. MFCC diekstrak sebanyak 20 koefisien.
5. Fitur akhir dibentuk dari mean dan standar deviasi MFCC serta delta MFCC.
6. Model SVM RBF dilatih untuk mengklasifikasi label bunga.

Seluruh proses ASR berjalan lokal di aplikasi: penyimpanan dataset, ekstraksi MFCC, training, dan prediksi tidak mengirim audio ke API luar. Model tersimpan di:

```text
models/asr_flower_model.joblib
```

Dataset tersimpan di:

```text
data/dataset/<label_bunga>/
```

## Endpoint API

- `GET /api/asr/status` untuk melihat jumlah dataset dan status model.
- `POST /api/dataset/sample` untuk menyimpan sampel audio berlabel.
- `POST /api/dataset/upload` untuk menyimpan banyak file audio berlabel.
- `POST /api/asr/train` untuk melatih model.
- `POST /api/asr/predict` untuk prediksi audio baru.
- `POST /api/tts/synthesize` untuk membuat audio TTS MP3.

## Catatan Dataset

Karena model dibuat untuk kata/perintah terbatas, kualitas dataset sangat menentukan hasil. Rekomendasi pengambilan data:

- Rekam pada ruangan yang tidak terlalu bising.
- Gunakan beberapa pembicara dari anggota kelompok.
- Variasikan intonasi dan jarak mikrofon.
- Jaga tiap rekaman tetap pendek, cukup satu kata bunga.
- Usahakan jumlah sampel tiap label seimbang.

## Isi Laporan

Laporan Notion dapat memuat:

- Detail kelompok.
- Penjelasan metode ASR dan TTS.
- Implementasi fitur dan antarmuka.
- Pengujian tiap label bunga.
- Evaluasi confidence, akurasi, dan kendala Bahasa Indonesia.
