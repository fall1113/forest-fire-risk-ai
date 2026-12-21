# Forest Fire Risk AI

**Sistem Klasifikasi Tingkat Serasah Daun Berbasis CNN MobileNetV3Small dan Estimasi Indeks Kerawanan Lingkungan**

## 1. Deskripsi Proyek

**Forest Fire Risk AI** merupakan prototipe aplikasi web berbasis **Streamlit** untuk mengklasifikasikan tingkat banyaknya serasah daun dari citra digital dan menampilkan estimasi **Indeks Kerawanan Lingkungan (0–100)** berdasarkan informasi visual serasah dan parameter cuaca di lokasi pengamatan.

Klasifikasi citra memanfaatkan **Convolutional Neural Network (CNN)** dengan arsitektur **MobileNetV3Small**, menggunakan pendekatan *transfer learning* dan *fine-tuning*. Model dikembangkan dengan **TensorFlow/Keras** dan dijalankan untuk inferensi pada aplikasi Streamlit. Data cuaca diperoleh melalui **Open-Meteo API**, sedangkan **Folium** digunakan untuk mendukung pemilihan lokasi melalui peta interaktif.

Model membedakan tiga kategori serasah:

| Kelas | Interpretasi |
|---|---|
| **Minim** | Serasah daun yang tampak pada citra relatif sedikit. |
| **Sedang** | Serasah daun yang tampak pada citra berada pada tingkat menengah. |
| **Banyak** | Serasah daun yang tampak pada citra relatif banyak. |

> **Catatan ilmiah:** Kelas serasah dan Indeks Kerawanan Lingkungan adalah **indikator pendukung yang bersifat eksperimental**, bukan hasil pengukuran langsung probabilitas kebakaran atau sistem peringatan dini kebakaran hutan yang telah tervalidasi.

## 2. Live Demo

Akses aplikasi melalui:

**[Forest Fire Risk AI — Streamlit](https://forest-fire-risk-ai-gqm69kyqs5kapgnvrc3esr.streamlit.app/)**

> Jika aplikasi tidak dapat dibuka atau sedang tidak aktif, jalankan versi lokal melalui petunjuk instalasi di bawah. Tautan ini merupakan alamat deployment yang dicantumkan dalam dokumentasi proyek.

## 3. Teknologi yang Digunakan

| Teknologi | Fungsi |
|---|---|
| **Python** | Bahasa pemrograman utama aplikasi. |
| **TensorFlow & Keras** | Pengembangan model, pemuatan model, dan inferensi Deep Learning. |
| **MobileNetV3Small** | Arsitektur CNN untuk klasifikasi citra serasah daun. |
| **Streamlit** | Antarmuka dashboard berbasis web. |
| **Open-Meteo API** | Penyedia data cuaca berdasarkan koordinat pengamatan. |
| **Folium** | Visualisasi peta interaktif dan dukungan pemilihan lokasi. |
| **Google Colab** | Lingkungan pengembangan dan pelatihan model. |

## 4. Metode Machine Learning

Model klasifikasi menggunakan **MobileNetV3Small (V7)** dengan bobot awal pralatih **ImageNet**. Pendekatan *transfer learning* digunakan untuk memanfaatkan representasi fitur yang telah dipelajari, sedangkan *fine-tuning* digunakan untuk menyesuaikan sebagian parameter model terhadap dataset serasah daun.

Konfigurasi yang digunakan dalam pengembangan model:

- **Input citra:** RGB, ukuran **224 × 224 piksel**.
- **Arsitektur:** MobileNetV3Small.
- **Pendekatan pelatihan:** *Transfer learning* dan *fine-tuning*.
- **Optimizer:** Adam.
- **Loss function:** Sparse Categorical Crossentropy.
- **Keluaran klasifikasi:** **Minim**, **Sedang**, dan **Banyak**.
- **Format model:** `.keras`.

Lokasi file model yang dirujuk dalam dokumentasi proyek:

```text
models_V7/mobilenetv3_v7_finetuned_best.keras
```

**Penting:** File model harus tersedia pada path yang benar atau disediakan melalui mekanisme pemuatan model yang diterapkan pada source code. Urutan label, normalisasi citra, dan proses preprocessing saat inferensi harus konsisten dengan proses pelatihan.

## 5. Instalasi dan Menjalankan Aplikasi Secara Lokal

### 5.1 Persyaratan

Sebelum instalasi, siapkan:

- **Python** dengan versi yang sesuai dengan dependensi proyek dan model TensorFlow/Keras.
- **Git** untuk mengunduh repository.
- **Koneksi internet** untuk mengakses Open-Meteo API.
- Browser modern, seperti Chrome, Edge, atau Firefox.

### 5.2 Clone repository

Buka Terminal, Command Prompt, atau PowerShell, kemudian jalankan:

```bash
git clone https://github.com/fall1113/forest-fire-risk-ai.git
cd forest-fire-risk-ai
```

### 5.3 Membuat virtual environment

```bash
python -m venv .venv
```

Aktifkan lingkungan virtual sesuai sistem operasi:

**Windows — Command Prompt (CMD):**

```cmd
.venv\Scripts\activate.bat
```

**Windows — PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

> Pada sebagian sistem, perintah Python menggunakan `python3` alih-alih `python`. Jika aktivasi PowerShell dibatasi kebijakan eksekusi, gunakan Command Prompt atau sesuaikan kebijakan di perangkat milik sendiri.

### 5.4 Instalasi dependency

Dengan virtual environment aktif, jalankan:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> Pastikan `requirements.txt` tersedia dan memuat library yang benar-benar digunakan oleh aplikasi. Versi paket sebaiknya konsisten dengan lingkungan pengembangan/pelatihan model.

### 5.5 Menjalankan aplikasi

Jika entrypoint proyek bernama `app.py`, jalankan:

```bash
python -m streamlit run app.py
```

Buka browser dan akses:

**http://localhost:8501**

Jika aplikasi menggunakan nama atau lokasi entrypoint yang berbeda, sesuaikan perintah tersebut dengan source code repository.

### 5.6 Menghentikan aplikasi

Kembali ke terminal, lalu tekan **`Ctrl + C`**. Untuk keluar dari virtual environment, jalankan `deactivate`.

## 6. Panduan Penggunaan Aplikasi

1. **Buka aplikasi** melalui tautan Live Demo atau alamat lokal `http://localhost:8501`.
2. **Pilih lokasi pengamatan** melalui input koordinat manual, GPS (jika fitur dan izin browser tersedia), atau peta interaktif.
3. **Periksa informasi cuaca** yang ditampilkan untuk lokasi terpilih, seperti suhu, kelembapan, kecepatan angin, dan curah hujan dalam 24 jam sesuai implementasi aplikasi.
4. **Siapkan citra serasah daun** yang cukup jelas dan mewakili permukaan tanah pada lokasi pengamatan.
5. **Unggah foto** dengan format JPG/JPEG/PNG atau gunakan pengambilan gambar jika fitur kamera tersedia.
6. **Jalankan analisis** melalui kontrol prediksi yang tersedia pada aplikasi.
7. **Baca hasil klasifikasi CNN:** **Minim**, **Sedang**, atau **Banyak**.
8. **Amati Indeks Kerawanan Lingkungan (0–100)** yang ditampilkan berdasarkan kombinasi klasifikasi serasah dan parameter cuaca.

**Interpretasi hasil:** Skor indeks adalah nilai heuristik yang dibuat untuk prototipe akademik. **Nilai 0–100 tidak boleh diartikan sebagai persentase peluang terjadinya kebakaran**, kecuali metode tersebut telah dikalibrasi dan divalidasi untuk makna probabilistik.

**Catatan penggunaan:** GPS browser dapat memerlukan izin lokasi dan koneksi aman (HTTPS). Data cuaca bergantung pada koneksi internet, ketersediaan API, lokasi terpilih, dan karakteristik data yang disediakan Open-Meteo.

## 7. Deployment Menggunakan Streamlit Community Cloud

Jika aplikasi belum ter-deploy, gunakan langkah berikut:

1. **Pastikan repository siap:** source code, file `requirements.txt`, dan model `.keras` (atau cara pemuatan model yang memang diterapkan) tersedia dan dapat diakses.
2. Buka **[Streamlit Community Cloud](https://share.streamlit.io/)** dan masuk menggunakan akun GitHub yang memiliki akses ke repository.
3. Pilih **Create app**, kemudian pilih deployment dari repository GitHub.
4. Isi **repository** dengan `fall1113/forest-fire-risk-ai`, pilih **branch** yang digunakan (misalnya `main`), lalu tentukan **main file path** sesuai file utama aplikasi (misalnya `app.py`).
5. Jika diperlukan, buka **Advanced settings** dan pilih versi Python yang kompatibel dengan TensorFlow/Keras yang dipakai.
6. Klik **Deploy** dan pantau log instalasi dependency serta startup aplikasi.
7. Setelah URL aplikasi aktif, **uji pengambilan cuaca, pemilihan lokasi, unggah citra, inferensi model, dan tampilan indeks**.
8. Cantumkan URL aplikasi yang telah diuji pada bagian **Live Demo**.

**Dokumentasi resmi:** [Deploy your app — Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

> **Jika aplikasi sudah berhasil di-deploy**, tidak perlu melakukan deployment baru hanya untuk memperbarui README. Perbarui `README.md` pada repository yang sama. Perubahan kode dan dependency yang dikirim ke branch deployment dapat memicu pembaruan aplikasi secara otomatis.

## 8. Kendala Umum dan Solusi

| Kendala | Pemeriksaan awal |
|---|---|
| `git` tidak dikenali | Pastikan Git sudah terpasang dan dapat dijalankan melalui terminal. |
| `ModuleNotFoundError` | Aktifkan virtual environment dan pasang dependency dengan `pip install -r requirements.txt`. |
| File model tidak ditemukan | Periksa keberadaan model dan penulisan path relatif terhadap root repository. |
| Gagal memuat `.keras` | Periksa kompatibilitas versi TensorFlow/Keras serta format dan komponen model. |
| Data cuaca tidak tampil | Periksa internet, koordinat, status Open-Meteo, dan log/error aplikasi. |
| GPS tidak tersedia | Berikan izin lokasi pada browser atau gunakan input koordinat/peta manual. |
| Deploy gagal | Periksa log Streamlit Cloud, file entrypoint, versi Python, dependency, dan akses file model. |

## 9. Batasan Sistem

- Model mengklasifikasikan **karakteristik visual serasah daun**, bukan mendeteksi api atau memprediksi kejadian kebakaran secara langsung.
- Estimasi Indeks Kerawanan Lingkungan menggunakan **formula heuristik eksperimental** yang menggabungkan informasi klasifikasi serasah dan parameter cuaca.
- Akurasi klasifikasi bergantung pada kualitas dan karakteristik data pelatihan, kondisi pencahayaan, sudut pengambilan gambar, serta kesesuaian citra pengguna dengan distribusi data pelatihan.
- Informasi cuaca bersumber dari layanan eksternal dan tidak menggantikan pengukuran lapangan setempat.
- Sistem ini ditujukan untuk **pembelajaran, penelitian, dan demonstrasi prototipe akademik**, bukan sebagai sistem peringatan dini atau dasar tunggal pengambilan keputusan keselamatan kebakaran hutan.

## 10. Repository

**Source code:** https://github.com/fall1113/forest-fire-risk-ai

**Live demo:** https://forest-fire-risk-ai-gqm69kyqs5kapgnvrc3esr.streamlit.app/

## 11. Lisensi

Periksa file **`LICENSE`** pada repository jika tersedia. Apabila belum ada lisensi yang ditetapkan, hak penggunaan, modifikasi, dan distribusi kode mengikuti ketentuan pemilik repository.
