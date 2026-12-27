# Deploy aplikasi

## Versi Streamlit (`app.py`) ke Streamlit Community Cloud

Gratis, dan aplikasinya diambil langsung dari repo GitHub.

1. Pastikan proyek sudah di-push ke GitHub (repo boleh public).
2. Buka https://share.streamlit.io lalu masuk dengan akun GitHub.
3. Klik **Create app**, lalu pilih **Yup, I have an app**.
4. Isi **Repository** dengan repo ini, **Branch** `main`, dan **Main file path** `app.py`.
5. Isi **App URL** sesuai nama yang diinginkan.
6. Buka **Advanced settings**, pilih **Python 3.12**, lalu klik **Deploy**.
7. Tunggu sampai aplikasi terbuka (pertama kali agak lama karena memasang TensorFlow). Link `.streamlit.app` yang didapat ditaruh di bagian Live Demo README.

Streamlit Cloud memasang paket dari `requirements.txt`. File itu sengaja hanya berisi paket untuk menjalankan aplikasi (Streamlit, TensorFlow versi CPU, NumPy, Pillow) supaya cepat dan hemat memori. Tema aplikasi diambil dari `.streamlit/config.toml`.

### Catatan

- Memori aplikasi gratis terbatas (sekitar 2,7 GB). Setelah online, coba juga fitur bandingkan model dan 4 skenario untuk memastikan tidak kehabisan memori.
- Aplikasi tidur kalau lama tidak dibuka. Buka sekali sebelum presentasi supaya sudah bangun.
- Riwayat pengecekan disimpan terpisah untuk tiap pengunjung, di memori sesi browser masing-masing. Pengunjung lain tidak bisa melihatnya, foto yang diunggah tidak disimpan di disk server, dan riwayatnya kosong lagi kalau halaman di-refresh. Tiap pengunjung menyimpan paling banyak 30 pengecekan terakhir supaya memori tetap hemat. Pilihan model dan batas "kurang yakin" di halaman Tentang model juga berlaku per pengunjung.
- Kalau ada perubahan, cukup push ke GitHub. Aplikasi akan diperbarui otomatis.

## Versi Flask (`web/`)

Versi Flask dijalankan di laptop:

```
python -m pdm run python web/server.py
```

lalu buka http://127.0.0.1:5000.

`Dockerfile` dan `.dockerignore` sudah disiapkan untuk server yang mendukung Docker. Catatan: Hugging Face Spaces jenis Docker sekarang hanya bisa dibuat dengan akun berbayar (PRO), jadi untuk live demo gratis pakai versi Streamlit di atas.
