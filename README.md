# Forest Fire Risk AI

**Sistem Klasifikasi Tingkat Serasah Daun Menggunakan Deep Learning Berbasis CNN MobileNetV3Small**

## Deskripsi Proyek

Forest Fire Risk AI merupakan aplikasi berbasis web yang dikembangkan untuk mengklasifikasikan tingkat banyaknya serasah daun melalui analisis citra digital menggunakan metode Deep Learning serta mengestimasi indeks kerawanan lingkungan dengan data cuaca dari Open-Meteo API.

Sistem menggunakan arsitektur Convolutional Neural Network (CNN) MobileNetV3Small dengan pendekatan *transfer learning* dan *fine-tuning*. Model dilatih menggunakan TensorFlow dan Keras, kemudian diintegrasikan ke aplikasi web interaktif menggunakan Streamlit.

Hasil klasifikasi dibagi menjadi tiga kategori:

- **Minim:** Citra menunjukkan jumlah serasah daun relatif sedikit.
- **Sedang:** Citra menunjukkan jumlah serasah daun pada tingkat menengah.
- **Banyak:** Citra menunjukkan jumlah serasah daun relatif banyak.

Klasifikasi ini digunakan sebagai indikator visual kondisi serasah. Hasil prediksi tidak dapat dijadikan satu-satunya dasar untuk menentukan risiko kebakaran hutan secara keseluruhan.

## Live Demo

Aplikasi dapat diakses langsung secara online melalui tautan berikut:  
🔗 **https://forest-fire-risk-ai-gqm69kyqs5kapgnvrc3esr.streamlit.app/**

## Teknologi yang Digunakan

| Teknologi | Fungsi |
|---|---|
| Python | Bahasa pemrograman utama |
| TensorFlow & Keras | Pengembangan dan inferensi model Deep Learning |
| MobileNetV3Small | Arsitektur CNN untuk klasifikasi citra serasah |
| Streamlit | Antarmuka aplikasi dashboard berbasis web |
| Open-Meteo API | Pengambilan data cuaca aktual di lokasi pengamatan |
| Folium | Peta interaktif pemilihan titik koordinat pengamatan |
| Google Colab | Lingkungan pelatihan model |

## Instalasi dan Menjalankan Aplikasi Secara Lokal

### 1. Clone Repository

```bash
git clone https://github.com
cd forest-fire-risk-ai
```

### 2. Membuat Virtual Environment

```bash
python -m venv .venv
```

Aktivasi untuk Windows:

```bash
.venv\Scripts\activate
```

Aktivasi untuk Linux/macOS:

```bash
source .venv/bin/activate
```

### 3. Instalasi Library

```bash
python -m pip install -r requirements.txt
```

### 4. Menjalankan Aplikasi

```bash
python -m streamlit run app.py
```

Aplikasi secara default dapat diakses melalui browser di:

`http://localhost:8501`

## Cara Penggunaan

1. Buka tautan Live Demo atau jalankan aplikasi secara lokal melalui Streamlit.
2. Tentukan titik koordinat lokasi pengamatan melalui input manual, GPS, atau peta interaktif.
3. Periksa indikator cuaca aktual (suhu, kelembapan, kecepatan angin, dan curah hujan 24 jam) yang dimuat otomatis.
4. Unggah foto atau ambil gambar permukaan tanah/serasah daun dengan format JPG, JPEG, atau PNG.
5. Sistem akan memproses gambar dan menampilkan hasil klasifikasi (**Minim**, **Sedang**, atau **Banyak**) beserta skor **Indeks Kerawanan Lingkungan** (0–100).

## Metode Machine Learning

Model dikembangkan menggunakan **MobileNetV3Small (V7)** yang telah memiliki bobot pralatih dari ImageNet. Pendekatan *transfer learning* dimanfaatkan untuk melakukan ekstraksi fitur citra, sedangkan *fine-tuning* digunakan untuk menyesuaikan model dengan karakteristik dataset serasah daun.

Citra diproses menggunakan ukuran masukan **224 × 224 piksel** dalam format RGB. Proses pelatihan menggunakan optimizer Adam dan fungsi loss Sparse Categorical Crossentropy. Model hasil pelatihan disimpan dalam format `.keras` (`models_V7/mobilenetv3_v7_finetuned_best.keras`) dan digunakan untuk menjalankan inferensi pada aplikasi Streamlit.

## Batasan Sistem

Model melakukan klasifikasi berdasarkan karakteristik visual citra serasah daun, sedangkan indeks kerawanan menggunakan formula heuristik eksperimental yang menggabungkan klasifikasi serasah dan estimasi cuaca Open-Meteo.

Oleh karena itu, hasil aplikasi ini ditujukan sebagai prototipe akademik dan informasi pendukung, bukan sistem peringatan dini kebakaran hutan resmi.

## Repository

Source Code: https://github.com/fall1113/forest-fire-risk-ai

## Lisensi

Informasi lisensi mengikuti ketentuan yang ditetapkan pemilik repository.
