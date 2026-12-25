# Forest Fire Risk AI

**Sistem Klasifikasi Tutupan Serasah Daun, Analisis Konteks Cuaca, dan Monitoring Laporan Lingkungan Berbasis Web**

![Forest Fire Risk AI — banner](assets/forest_banner.png)

![Version](https://img.shields.io/badge/Version-V8.1%20Smart%20Camera-176B50?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-MobileNetV3Small-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![Supabase](https://img.shields.io/badge/Supabase-PostgreSQL-3ECF8E?style=flat-square&logo=supabase&logoColor=white)
![Status](https://img.shields.io/badge/Status-Prototipe%20Akademik-64748B?style=flat-square)

> **Catatan ilmiah:** Forest Fire Risk AI merupakan **prototipe akademik untuk analisis kondisi serasah dan lingkungan**, bukan alat pendeteksi api, prediktor probabilitas kejadian kebakaran, ataupun sistem peringatan dini kebakaran resmi. Indeks kerawanan yang ditampilkan adalah **heuristik eksperimental** dan memerlukan kalibrasi serta validasi lapangan.

## 1. Ringkasan proyek

**Forest Fire Risk AI V8.1** adalah aplikasi web berbasis **Streamlit** yang menggabungkan klasifikasi citra serasah daun menggunakan **Convolutional Neural Network (CNN) MobileNetV3Small V7**, estimasi cuaca dari **Open-Meteo API**, dan **Weighted Scoring** untuk menyajikan indeks kerawanan lingkungan pada rentang **0–100**.

Versi 8.1 memperluas aplikasi menjadi sistem pengamatan yang dapat digunakan secara bertahap: foto dapat diambil melalui browser, dicatat waktu dan lokasinya, disimpan sebagai **paket ZIP** atau **draft pribadi di Supabase**, lalu dianalisis dan dilaporkan pada hari yang berbeda. Laporan permanen dapat ditinjau oleh petugas melalui dashboard monitoring dengan autentikasi dan pengaturan hak akses.

**Tujuan pengembangan:** membantu dokumentasi dan peninjauan kondisi tutupan serasah berbasis citra dan cuaca, sekaligus menguji integrasi machine learning, geolokasi, data historis, dan sistem pelaporan berbasis database.

## 2. Fitur utama

| Modul | Kemampuan |
|---|---|
| **Klasifikasi serasah** | MobileNetV3Small V7 mengelompokkan foto menjadi **Minim**, **Sedang**, atau **Banyak**, disertai probabilitas keluaran model. |
| **Dashboard analisis** | Menampilkan hasil CNN, parameter cuaca, indeks 0–100, kontribusi per faktor, peta, serta interpretasi dan rekomendasi. |
| **Smart Camera** | Mengambil foto langsung dari browser; mencatat waktu pertama kali foto diterima server dan lokasi pengamatan yang dikonfirmasi pengguna. |
| **Timestamp & EXIF** | Menghasilkan foto dokumentasi bertimestamp dan JPEG asli dengan metadata tanggal/zona waktu/GPS. Foto asli digunakan untuk inferensi CNN. |
| **Paket foto portabel** | Mengunduh ZIP yang berisi foto asli, foto bertimestamp, `manifest.json`, dan petunjuk. Paket dapat dibuka kembali pada hari lain. |
| **Cuaca sesuai waktu foto** | Menyimpan *snapshot* estimasi cuaca saat pengambilan bila tersedia; jika diperlukan, mengambil estimasi historis berdasarkan waktu dan koordinat foto. |
| **Draft pengamatan** | Menyimpan foto dan metadata secara privat di **Supabase Storage** dan tabel `capture_drafts` sebelum dilaporkan. |
| **Laporan permanen** | Mengirim hasil analisis dan data pengamatan ke PostgreSQL, dengan foto laporan disimpan pada bucket terpisah. |
| **Akun & monitoring petugas** | Login pengguna/petugas, filter laporan, peta lokasi, ekspor CSV, pembaruan status, penugasan, dan riwayat tindak lanjut. |
| **Riwayat sesi** | Menyimpan analisis sementara selama sesi Streamlit dan menyediakan ekspor CSV. Berbeda dari laporan permanen di Supabase. |

### Menu aplikasi

`Dashboard` · `Analisis Baru` · `Riwayat Analisis` · `Smart Camera & Draft` · `Tentang Sistem` · `Akun & Login` · `Monitoring Petugas`

## 3. Arsitektur sistem

```mermaid
flowchart TD
    A[Foto serasah: kamera atau unggah] --> B[Waktu, GPS / titik peta, dan metadata foto]
    B --> C[MobileNetV3Small V7]
    B --> D[Open-Meteo: cuaca saat foto / historis]
    C --> E[Weighted Scoring 0–100]
    D --> E
    E --> F[Dashboard hasil analisis]
    B --> G[Smart Camera: ZIP / Draft Pribadi]
    G --> H[(Supabase: capture_drafts dan foto-draft)]
    H --> B
    F --> I{Tindak lanjut}
    I --> J[Riwayat sesi lokal]
    I --> K[Laporan permanen]
    K --> L[(Supabase: reports dan foto-laporan)]
    L --> M[Monitoring Tim Kebersihan]
    M --> N[Verifikasi, penugasan, dan status]
```

**Pemisahan data:** draft pribadi bukan laporan resmi. Laporan baru masuk ke dashboard petugas setelah pengguna melakukan analisis dan menekan **Kirim Laporan Permanen**.

## 4. Model machine learning

Model yang digunakan adalah **MobileNetV3Small V7** berbasis *transfer learning* dan *fine-tuning*, dengan TensorFlow/Keras.

| Aspek | Konfigurasi |
|---|---|
| Arsitektur | MobileNetV3Small |
| Input | RGB **224 × 224 piksel** |
| Preprocessing inferensi | Orientasi EXIF diperbaiki, *resize* bilinear TensorFlow, nilai piksel **0–255** karena preprocessing MobileNetV3 aktif di model |
| Keluaran | Tiga probabilitas kelas dengan Softmax |
| Urutan indeks keluaran model | `banyak`, `minim`, `sedang` |
| File model | `models_V7/mobilenetv3_v7_finetuned_best.keras` |
| Label | `models_V7/class_names.json` |

**Perhatian:** urutan kelas pada `class_names.json` harus dipertahankan persis `['banyak', 'minim', 'sedang']`. Jangan melakukan normalisasi tambahan `/255` pada input inferensi, karena akan mengubah distribusi masukan yang diharapkan model ini.

### Evaluasi model V7

Berikut hasil **evaluasi internal** yang dilaporkan pada tahap pengembangan model V7, bukan hasil uji lapangan independen atau pengujian ulang otomatis saat aplikasi dijalankan.

| Evaluasi internal | Akurasi | Macro F1-score |
|---|---:|---:|
| Validasi | 77,69% | 76,77% |
| Testing internal | **77,50%** | 76,27% |

Pengembangan V7 menggunakan **850 citra** dalam dokumentasi eksperimen: **609 training**, **121 validasi**, dan **120 testing internal**. Nilai tersebut merupakan **kinerja klasifikasi serasah**, bukan akurasi prediksi kejadian kebakaran atau validasi Weighted Scoring. Repository ini berfokus pada **inferensi/deployment model terlatih**; folder data contoh tidak berisi seluruh dataset pelatihan.

## 5. Indeks kerawanan lingkungan

Indeks dihitung dari lima faktor yang telah dinormalisasi ke skala 0–100:

$$
I = 0{,}25S + 0{,}25T + 0{,}30H + 0{,}10W + 0{,}10P
$$

| Faktor | Bobot | Sumber parameter asli | Satuan parameter asli |
|---|---:|---|---|
| **S — Serasah** | 25% | Kombinasi probabilitas kelas CNN | Skor tanpa satuan (0–100) |
| **T — Suhu** | 25% | Temperatur udara dari Open-Meteo | °C |
| **H — Udara kering** | 30% | Diturunkan dari kelembapan relatif | % RH |
| **W — Kecepatan angin** | 10% | Kecepatan angin dari Open-Meteo | km/jam |
| **P — Minim hujan** | 10% | Diturunkan dari akumulasi curah hujan 24 jam | mm |

Skor serasah dihitung dari probabilitas model: `S = 15 × P(minim) + 55 × P(sedang) + 90 × P(banyak)`. Faktor cuaca dinormalisasi menurut fungsi pada `app.py`, lalu dikalikan bobotnya masing-masing.

**Satuan harus dibedakan:** suhu, kelembapan, angin, dan hujan mempunyai satuan fisik; nilai batang kontribusi pada dashboard ditampilkan sebagai **poin indeks**, bukan °C, % RH, km/jam, atau mm.

| Rentang indeks | Kategori tampilan |
|---|---|
| 0 ≤ I < 35 | **Rendah** |
| 35 ≤ I < 65 | **Sedang** |
| 65 ≤ I ≤ 100 | **Tinggi** |

> **Batasan:** bobot, normalisasi, dan ambang kategori merupakan asumsi desain prototipe. Indeks **bukan persentase kemungkinan kebakaran** dan belum dikalibrasi terhadap data kejadian kebakaran aktual.

## 6. Smart Camera: foto sekarang, laporan kemudian

1. Buka **Smart Camera & Draft → Ambil Foto**.
2. Tentukan lokasi melalui GPS browser (dengan izin pengguna), peta interaktif, atau koordinat manual; verifikasi titik pengamatan.
3. Pilih zona waktu yang sesuai, misalnya `Asia/Jakarta` untuk WIB.
4. Ambil foto serasah menggunakan kamera browser.
5. Periksa timestamp, koordinat, sumber lokasi, dan *snapshot* estimasi cuaca yang tersedia.
6. Simpan sebagai **ZIP** untuk digunakan kembali dari perangkat lain, atau sebagai **Draft Pribadi di Supabase** setelah login.
7. Ketika akan melapor, buka **Buka Paket ZIP** atau **Draft Tersimpan**, pilih foto, lalu lanjutkan ke analisis AI.
8. Periksa ulang waktu dan lokasi, kemudian kirim hasilnya melalui **Kirim Laporan Permanen**.

**Isi paket ZIP Smart Camera:**

```text
foto_asli_exif.jpg      # Input CNN; memiliki metadata EXIF
foto_timestamp.jpg      # Dokumentasi visual bertimestamp
manifest.json           # Waktu, zona waktu, lokasi, checksum, dan konteks cuaca
PETUNJUK.txt            # Petunjuk penggunaan paket
```

Timestamp adalah **waktu pertama kali file foto diterima server Streamlit**, bukan jaminan waktu rana kamera. Lokasi dapat berupa geolokasi browser atau titik yang dikonfirmasi pengguna. Metadata dan checksum membantu konsistensi arsip, **tidak menjamin keaslian forensik foto**.

Untuk foto lama, aplikasi memakai *snapshot* cuaca yang tersimpan bila tersedia. Jika tidak, aplikasi mencoba estimasi cuaca historis dari Open-Meteo; data yang tidak tersedia **tidak diganti diam-diam** dengan cuaca saat laporan dibuat.

## 7. Teknologi yang digunakan

| Teknologi | Peran |
|---|---|
| **Python 3.12** | Bahasa pemrograman dan lingkungan lokal yang digunakan dalam pengujian proyek |
| **Streamlit** | Antarmuka web, kamera, unggah foto, visualisasi dan dashboard |
| **TensorFlow / Keras** | Pemuatan model V7 dan inferensi CNN |
| **Pillow, NumPy, Pandas** | Pemrosesan citra, EXIF, perhitungan dan tabel |
| **Open-Meteo API** | Estimasi cuaca terkini dan historis |
| **Folium & Streamlit-Folium** | Peta titik pengamatan |
| **Streamlit Geolocation** | Permintaan lokasi perangkat melalui browser |
| **Supabase Auth** | Registrasi, login dan peran akun |
| **Supabase PostgreSQL** | Laporan, profil, peristiwa penanganan dan metadata draft |
| **Supabase Storage** | Penyimpanan privat JPEG draft dan laporan |

Implementasi koneksi Supabase menggunakan permintaan **REST API melalui `requests`**, bukan ketergantungan langsung pada paket `supabase-py`.

## 8. Struktur repository

```text
forest_fire_ai_V8_1_FINAL/
├── app.py                         # Entry point Streamlit
├── smart_camera.py                # Timestamp, EXIF GPS, ZIP dan validasi manifest
├── photo_context.py               # Pembacaan EXIF dan sanitasi citra
├── weather_history.py             # Cuaca pada waktu pengambilan foto
├── report_database.py             # Autentikasi, REST Supabase, draft dan laporan
├── petugas_dashboard.py           # Login dan monitoring petugas
├── fitur_pilih_lokasi.py          # Pemilihan titik di peta
├── fitur_perbarui_lokasi_gps.py   # Geolokasi browser
├── requirements.txt
├── supabase_schema.sql            # Struktur database dasar V8
├── supabase_smart_camera_v81.sql  # Migrasi tambahan draft V8.1
├── models_V7/
│   ├── class_names.json
│   └── mobilenetv3_v7_finetuned_best.keras
├── assets/
│   └── forest_banner.png
├── data/
│   ├── metadata_template.csv
│   └── raw/                      # Contoh struktur dataset, bukan dataset penuh
├── tests/
├── .streamlit/
│   ├── config.toml
│   └── secrets.toml.example
├── PANDUAN_V8.md
├── PANDUAN_SMART_CAMERA_V8_1.md
└── README.md
```

**Catatan GitHub:** unggah **isi folder proyek** ke root repository agar `app.py` dan `requirements.txt` berada di root. Jangan mengunggah folder `.venv`, `__pycache__`, atau `.streamlit/secrets.toml`.

## 9. Instalasi lokal

**Persyaratan:** Python **3.12 (64-bit)**, koneksi internet, dan browser modern. Untuk pengambilan foto dan GPS diperlukan izin kamera/lokasi di browser.

### Windows (PowerShell / VS Code)

Jalankan perintah berikut dari folder yang berisi `app.py`:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Buka **http://localhost:8501**. Hentikan server dengan `Ctrl + C`.

### Linux / macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Tanpa koneksi Supabase, fitur klasifikasi dan dashboard lokal masih dapat digunakan, tetapi **login, draft cloud, laporan permanen, dan monitoring bersama memerlukan konfigurasi Supabase**.

## 10. Konfigurasi Supabase

### A. Siapkan skema database

Buat proyek Supabase, lalu buka **SQL Editor**:

- **Proyek baru:** jalankan `supabase_schema.sql`, kemudian `supabase_smart_camera_v81.sql`.
- **Proyek V8 yang sudah aktif:** jalankan **hanya** `supabase_smart_camera_v81.sql` jika migrasi V8.1 belum diterapkan.

Pastikan tabel berikut tersedia:

| Tabel `public` | Fungsi |
|---|---|
| `profiles` | Akun dan peran `reporter`, `petugas`, atau `admin` |
| `reports` | Hasil analisis dan laporan yang dikirim |
| `report_events` | Riwayat perubahan status/penugasan |
| `capture_drafts` | Metadata draft foto yang hanya dapat diakses pemiliknya |

Pastikan bucket Storage **`foto-draft`** dan **`foto-laporan`** berstatus **private**, dengan RLS/policies yang sesuai. Verifikasi izin menggunakan akun berbeda sebelum aplikasi dipakai publik.

### B. Atur Streamlit Secrets

Salin `.streamlit/secrets.toml.example` menjadi `.streamlit/secrets.toml` pada komputer lokal:

```toml
[supabase]
url = "https://PROJECT_REF.supabase.co"
anon_key = "sb_publishable_GANTI_DENGAN_KEY_PROYEK"
```

Gunakan **Project URL** tanpa akhiran `/rest/v1/`, dan **publishable key** (`sb_publishable_...`) dari Supabase. Nama konfigurasi `anon_key` adalah nama yang dibaca oleh kode proyek. **Jangan** memasukkan `sb_secret_...`, `service_role`, password database, atau nilai kredensial asli ke GitHub.

Di **Streamlit Community Cloud**, salin konfigurasi yang sama ke **App settings → Secrets**. File `.streamlit/secrets.toml` lokal sudah dikecualikan dalam `.gitignore`.

### C. Login dan peran petugas

Akun baru mendaftar melalui **Akun & Login** dan secara default memiliki peran `reporter`. Untuk memberi akses monitoring, **administrator database** dapat mengubah peran akun yang telah terdaftar melalui SQL Editor:

```sql
UPDATE public.profiles
SET role = 'petugas'
WHERE email = 'petugas@contoh.ac.id'
RETURNING email, role;
```

Pengguna tersebut perlu login ulang agar aplikasi membaca peran terbarunya. Hak akses petugas **tidak** dapat diberikan sendiri dari formulir registrasi. Pengaturan konfirmasi email dan URL redirect dilakukan pada **Supabase Authentication**.

## 11. Monitoring dan siklus laporan

Laporan permanen masuk dengan status awal **Menunggu Verifikasi**. Petugas terautentikasi dapat membaca detail laporan, lokasi peta/Google Maps, foto, data cuaca, serta catatan pelapor; kemudian memverifikasi, menugaskan penanganan, memperbarui status, dan mengekspor laporan CSV.

Status yang tersedia: **Menunggu Verifikasi · Ditugaskan · Dalam Penanganan · Selesai · Ditolak**.

Dashboard petugas menggunakan pembaruan berkala **setiap 10 detik selama halaman aktif** dan menampilkan maksimum **400 laporan terbaru** pada ringkasan. Ini adalah mekanisme *polling*, bukan jaminan notifikasi instan atau sistem dispatch darurat.

Foto historis diberi penanda khusus dan harus diverifikasi kembali untuk mengetahui kondisi lapangan saat ini.

## 12. Pengujian

Jalankan pengujian unit setelah memasang `pytest`:

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest tests -q
```

Pengujian unit mencakup beberapa komponen metadata/EXIF, zona waktu, paket Smart Camera, checksum, dan pengolahan cuaca. **Pengujian unit tidak menggantikan pengujian layanan Supabase dan inferensi model pada lingkungan deployment.**

**Pemeriksaan manual sebelum presentasi/deploy:**

- [ ] Model V7 dapat memprediksi foto **serasah daun** yang sesuai dengan domain dataset.
- [ ] GPS dan waktu pengambilan dikonfirmasi pengguna.
- [ ] Foto Smart Camera berhasil diunduh sebagai JPEG/ZIP dan paket dapat dibuka kembali.
- [ ] Draft berhasil disimpan, dimuat ulang, dan dihapus melalui akun yang benar.
- [ ] Foto historis tetap memakai waktu/lokasi pengamatan, bukan waktu laporan.
- [ ] Laporan permanen muncul di `reports` dan dashboard petugas.
- [ ] Akun pelapor tidak bisa mengakses draft atau laporan privat pengguna lain.
- [ ] Petugas dapat memverifikasi, memperbarui status, dan meninjau riwayat tindak lanjut.

## 13. Deployment ke Streamlit Community Cloud

1. Buat repository GitHub dan unggah source code, aset, model V7, `requirements.txt`, serta file `.sql` **tanpa** kredensial lokal.
2. Masuk ke [Streamlit Community Cloud](https://share.streamlit.io/) dan pilih **Create app**.
3. Pilih repository dan branch, lalu isi **Main file path** dengan `app.py`.
4. Pada konfigurasi lanjut, pilih **Python 3.12** dan masukkan `[supabase]` pada **Secrets**.
5. Deploy dan tinjau log instalasi, lalu uji CNN, Smart Camera, Open-Meteo, login, draft, serta dashboard monitoring.
6. Setelah deployment V8.1 terbukti berjalan, tambahkan tautan aplikasi ke deskripsi repository GitHub.

> **Perhatian:** `localhost:8501` hanya dapat dibuka pada perangkat lokal. Deployment versi lama tidak otomatis menjadi V8.1 apabila repository atau branch yang dipakai berbeda.

## 14. Keterbatasan dan perlindungan data

- **Ruang lingkup AI:** model mengklasifikasikan **serasah daun**, bukan gambar api, kebakaran aktual, atau semua jenis objek. Foto di luar domain data pelatihan dapat tetap memperoleh label, tetapi hasilnya tidak layak dijadikan interpretasi kondisi serasah.
- **Validasi ilmiah:** metrik akurasi CNN berasal dari dataset internal; performa lapangan independen dan validasi indeks terhadap kejadian kebakaran belum tersedia.
- **Metadata foto:** EXIF, timestamp, dan koordinat dapat tidak tersedia, tidak akurat, atau dimanipulasi. Lokasi manual bukan GPS sensor; cap waktu server bukan bukti waktu rana.
- **Cuaca:** Open-Meteo menyediakan data/estimasi model pada area dan waktu tertentu, bukan pembacaan instrumen tepat di titik foto. Ketersediaan data historis tidak selalu dijamin.
- **Privasi:** foto, wajah, dan koordinat dapat mengandung informasi sensitif. Gunakan persetujuan pengunggah, minimalkan data yang dipublikasikan, dan jangan membagikan paket ZIP pribadi secara sembarangan.
- **Penyimpanan:** draft dan laporan menggunakan bucket berbeda; mengirim draft sebagai laporan dapat menghasilkan salinan berkas baru. Hapus draft yang tidak dibutuhkan sesuai kebijakan retensi.
- **Keamanan:** gunakan Supabase Auth, *private buckets*, dan Row Level Security; uji kebijakan akses, batas unggahan, dan pendaftaran akun sebelum penggunaan operasional.
- **Tujuan:** hasil proyek ditujukan untuk **demonstrasi akademik dan pengembangan lanjutan**, bukan pengganti penilaian lapangan atau informasi resmi instansi terkait.

## 15. Dokumentasi dan referensi

**Panduan dalam repository**

- [Panduan V8 — Database, Login, dan Monitoring](PANDUAN_V8.md)
- [Panduan Smart Camera V8.1](PANDUAN_SMART_CAMERA_V8_1.md)

**Dokumentasi teknologi**

- [Streamlit](https://docs.streamlit.io/)
- [Deployment Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
- [Pengelolaan Secrets Streamlit](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)
- [TensorFlow / Keras](https://www.tensorflow.org/)
- [Open-Meteo Forecast API](https://open-meteo.com/en/docs)
- [Open-Meteo Historical Forecast API](https://open-meteo.com/en/docs/historical-forecast-api)
- [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)
- [Supabase Row Level Security](https://supabase.com/docs/guides/database/postgres/row-level-security)

---

**Forest Fire Risk AI V8.1** · *MobileNetV3Small V7 · Smart Camera · Open-Meteo · Supabase*  
**Prototipe akademik — bukan sistem peringatan kebakaran resmi.**
