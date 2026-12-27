# Setup di VS Code (sekali jalan)

## 1. Taruh folder proyek di path pendek
Ekstrak ZIP proyek ke misalnya `D:\fruit-quality-classification-cnn-mobilenetv2\`.
Jangan di dalam `Downloads\...\...` yang panjang: Windows membatasi path 260 karakter, dan path dataset FruitNet sudah cukup panjang.

## 2. Buka di VS Code
`File → Open Folder…` → pilih folder `fruit-quality-classification-cnn-mobilenetv2` (folder induknya, bukan `source_code`).
Pastikan extension **Python** dan **Jupyter** sudah terpasang.

## 3. Buat environment
Pakai **PDM** (wajib di UAP):
```bash
pdm venv create 3.10        # atau versi Python lain 3.10–3.13 yang terpasang
pdm use .venv
pdm install
```
Atau pakai pip biasa:
```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## 4. Taruh dataset
Unduh **`FruitNetDataset.zip`** dari https://data.mendeley.com/datasets/b6fftwbr2v/3 dan taruh apa adanya di `data/raw/FruitNet/`.
Tidak perlu diekstrak, notebook mengekstrak sendiri (termasuk ZIP di dalam ZIP).

## 5. Jalankan notebook
Buka `source_code/fruit_quality_classification.ipynb` → **Select Kernel** → **Python Environments** → pilih `.venv` → **Run All**.
Hasil yang benar di bagian 2: 10 kelas, sekitar 11.300 gambar.

## 6. Jalankan web (setelah notebook selesai)
```bash
streamlit run app.py        # atau: pdm run app
```

## Catatan
- Kalau model sudah ada di `model/`, notebook memuat model itu dan tidak melatih ulang (`FORCE_RETRAIN = False`).
- GPU: di Windows TensorFlow hanya memakai CPU (GPU lewat WSL2). Training di CPU bisa beberapa jam.
- Uji cepat: set `QUICK_RUN = True` di cell konfigurasi. Setelah itu kembalikan ke `False` dan hapus isi `model/` sebelum training sungguhan.
