# Web Cek Buah (Flask)

Web sederhana untuk mengecek jenis dan kondisi buah dari foto, memakai model hasil notebook (CNN custom dan MobileNetV2) plus Grad-CAM.

## Menjalankan

Dari folder proyek (bukan dari dalam `web/`):

```bash
python -m pdm add flask              # sekali saja (sudah, kalau web versi sebelumnya pernah jalan)
python -m pdm run python web/server.py
```

Tanpa PDM: `pip install -r web/requirements.txt` lalu `python web/server.py`. Buka http://127.0.0.1:5000.

Web membaca `model/*.keras`, `model/model_config.json`, `model/label_map.json`, dan (bila ada) `reports/*.csv` serta foto contoh di `data/demo/`.

## Halaman

- **Cek foto**: unggah atau tarik foto, hasil berupa kalimat (jenis buah + kondisi), tingkat keyakinan, peluang tiap kelas, dan tombol untuk melihat Grad-CAM. Ada deretan foto contoh dari `data/demo` yang bisa langsung diklik, lengkap dengan label aslinya, untuk live demo.
- **Riwayat**: semua foto yang pernah dicek, dikelompokkan per tanggal, dengan ringkasan per jenis buah dan filter jenis/kondisi.
- **Tentang model**: perbandingan kedua model, kesalahan yang paling sering terjadi di data uji, hasil uji dengan foto contoh, cara kerja, dan pengaturan model serta batas "kurang yakin".

## Data

Riwayat disimpan di `web/instance/riwayat.db` (SQLite) dan fotonya di `web/instance/images/`. Tombol "Hapus semua riwayat" di halaman Riwayat mengosongkannya, misalnya sebelum presentasi.

Deploy ke internet: lihat `DEPLOY.md` di folder proyek (Hugging Face Spaces, Docker).
