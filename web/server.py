"""Web cek kualitas buah (Flask).

Jalankan dari folder proyek:
    python -m pdm run python web/server.py     -> http://127.0.0.1:5000
"""
import csv
import json
import os
import random
from datetime import datetime
from pathlib import Path

from flask import (
    Flask, abort, jsonify, redirect, render_template, request, send_from_directory, url_for,
)

import db
import inference as inf

ROOT = inf.ROOT
DEMO_DIR = ROOT / "data" / "demo"
REPORT_DIR = ROOT / "reports"
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024
app.config["TEMPLATES_AUTO_RELOAD"] = True  # perubahan template langsung terbaca tanpa restart
db.init()

LABEL = {c["label"]: c for c in inf.CLASSES}
BUAH = {}
for c in inf.CLASSES:
    BUAH.setdefault(c["fruit"], c["fruit_id"])


# ---------------------------------------------------------------- util
def settings():
    model = db.get_setting("model", inf.DEFAULT_MODEL)
    if model not in inf.CONFIG["models"]:
        model = inf.DEFAULT_MODEL
    return {"model": model, "ambang": float(db.get_setting("ambang", inf.DEFAULT_THRESHOLD))}


def row_dict(r, ambang=None):
    ambang = settings()["ambang"] if ambang is None else ambang
    d = dict(r)
    lab = LABEL[d["pred_label"]]
    d["buah"] = lab["fruit_id"]
    d["buah_key"] = lab["fruit"]
    d["warna"] = WARNA.get(lab["fruit"], "#7a7067")
    d["kondisi"] = lab["quality"]                      # good / bad
    d["kondisi_teks"] = "baik" if lab["quality"] == "good" else "busuk / rusak"
    d["ragu"] = d["keyakinan"] < ambang
    d["asli"] = LABEL[d["label_asli"]] if d.get("label_asli") in LABEL else None
    d["benar"] = (d["label_asli"] == d["pred_label"]) if d.get("label_asli") else None
    d["top3"] = json.loads(d["top3"]) if d.get("top3") else []
    d["img"] = url_for("img", name=f"{d['id']}.jpg")
    d["cam"] = url_for("img", name=f"{d['id']}_cam.jpg")
    d["tanggal"] = d["waktu"][:10]
    d["jam"] = d["waktu"][11:16]
    return d


@app.template_filter("pct")
def pct(v, digits=0):
    return "-" if v is None else f"{v * 100:.{digits}f}%".replace(".", ",")


@app.template_filter("tgl")
def tgl(s):
    bulan = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
    y, m, d = s[:10].split("-")
    return f"{int(d)} {bulan[int(m) - 1]} {y}"


WARNA = {"apple": "#d8473b", "banana": "#e2b021", "guava": "#86ad3f", "lime": "#6fa834", "orange": "#ee8420"}


@app.context_processor
def inject():
    return {"BUAH": BUAH, "WARNA": WARNA}


def contoh_demo(n_per_kelas=1):
    """Ambil foto acak dari data/demo, satu per kelas, untuk dicoba langsung."""
    if not DEMO_DIR.exists():
        return []
    out = []
    for kelas in sorted(p for p in DEMO_DIR.iterdir() if p.is_dir() and p.name in LABEL):
        files = [p for p in kelas.iterdir() if p.suffix.lower() in IMG_EXT]
        for p in random.sample(files, min(n_per_kelas, len(files))):
            out.append({"path": f"{kelas.name}/{p.name}", "url": url_for("demo_img", path=f"{kelas.name}/{p.name}")})
    random.shuffle(out)
    return out


def _simpan(img, nama_file, sumber, label_asli=None):
    cfg = settings()
    hasil = inf.predict(img, cfg["model"])
    with db.connect() as con:
        cur = con.execute(
            "INSERT INTO cek(waktu, nama_file, sumber, label_asli, model, pred_label, keyakinan, top3) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), nama_file, sumber, label_asli,
             hasil["model"], hasil["label"]["label"], hasil["confidence"], json.dumps(hasil["top3"])),
        )
        new_id = cur.lastrowid
        inf.thumb(img).save(db.IMG_DIR / f"{new_id}.jpg", quality=85)
        inf.overlay(img, hasil["cam"]).save(db.IMG_DIR / f"{new_id}_cam.jpg", quality=85)
        row = con.execute("SELECT * FROM cek WHERE id=?", (new_id,)).fetchone()
    return row_dict(row, cfg["ambang"])


# ---------------------------------------------------------------- halaman utama
@app.get("/")
def index():
    with db.connect() as con:
        terakhir = [row_dict(r) for r in con.execute("SELECT * FROM cek ORDER BY id DESC LIMIT 8")]
    return render_template("index.html", terakhir=terakhir, contoh=contoh_demo(), cfg=settings())


@app.post("/api/cek")
def api_cek():
    f = request.files.get("foto")
    if not f or Path(f.filename or "").suffix.lower() not in IMG_EXT:
        return jsonify(error="Filenya harus foto (jpg, png, atau webp)."), 400
    try:
        img = inf.open_image(f.read())
    except Exception:
        return jsonify(error="Fotonya nggak bisa dibuka. Coba file lain."), 400
    return jsonify(_simpan(img, f.filename, "upload"))


@app.post("/api/contoh")
def api_contoh():
    rel = request.form.get("path", "")
    p = (DEMO_DIR / rel).resolve()
    if DEMO_DIR.resolve() not in p.parents or not p.is_file():
        abort(404)
    kelas = p.parent.name if p.parent.name in LABEL else None
    return jsonify(_simpan(inf.open_image(p.read_bytes()), p.name, "contoh", kelas))


@app.get("/img/<path:name>")
def img(name):
    return send_from_directory(db.IMG_DIR, name, max_age=3600)


@app.get("/contoh/<path:path>")
def demo_img(path):
    return send_from_directory(DEMO_DIR, path, max_age=3600)


# ---------------------------------------------------------------- riwayat
@app.get("/riwayat")
def riwayat():
    buah = request.args.get("buah", "")
    kondisi = request.args.get("kondisi", "")
    with db.connect() as con:
        semua = [row_dict(r) for r in con.execute("SELECT * FROM cek ORDER BY id DESC")]
    rows = [r for r in semua
            if (not buah or r["buah_key"] == buah) and (not kondisi or r["kondisi"] == kondisi)]

    stat = {
        "total": len(semua),
        "baik": sum(r["kondisi"] == "good" for r in semua),
        "buruk": sum(r["kondisi"] == "bad" for r in semua),
        "ragu": sum(r["ragu"] for r in semua),
    }
    per_buah = []
    for k, nama in BUAH.items():
        sub = [r for r in semua if r["buah_key"] == k]
        if sub:
            baik = sum(r["kondisi"] == "good" for r in sub)
            per_buah.append({"nama": nama, "total": len(sub), "baik": baik, "buruk": len(sub) - baik})
    max_buah = max((b["total"] for b in per_buah), default=1)

    hari = {}
    for r in rows:
        hari.setdefault(r["tanggal"], []).append(r)
    return render_template("riwayat.html", hari=hari, stat=stat, per_buah=per_buah,
                           max_buah=max_buah, buah=buah, kondisi=kondisi, n=len(rows))


@app.post("/riwayat/hapus")
def riwayat_hapus():
    db.clear()
    return redirect(url_for("riwayat"))


@app.get("/riwayat/<int:cid>")
def detail(cid):
    with db.connect() as con:
        r = con.execute("SELECT * FROM cek WHERE id=?", (cid,)).fetchone()
    if not r:
        abort(404)
    # tombol "Kembali" mengantar ke tempat asal pengguna
    dari = request.args.get("dari", "riwayat")
    if dari == "beranda":
        kembali = (url_for("index") + "#barusan", "Kembali ke halaman depan")
    elif dari == "tentang":
        kembali = (url_for("tentang"), "Kembali ke Tentang model")
    elif dari == "cek":
        kembali = (url_for("index") + "#cek", "Kembali cek foto")
    else:
        kembali = (url_for("riwayat"), "Kembali ke riwayat")
    return render_template("detail.html", r=row_dict(r), kembali=kembali)


# ---------------------------------------------------------------- tentang model
def _read_csv(name):
    p = REPORT_DIR / name
    if not p.exists():
        return []
    with p.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@app.route("/tentang", methods=["GET", "POST"])
def tentang():
    pesan = None
    if request.method == "POST":
        if request.form.get("model") in inf.CONFIG["models"]:
            db.set_setting("model", request.form["model"])
        try:
            ambang = float(request.form.get("ambang", "").replace(",", "."))
            if 0.3 <= ambang <= 0.99:
                db.set_setting("ambang", ambang)
        except ValueError:
            pass
        pesan = "Tersimpan. Berlaku untuk pengecekan berikutnya."

    with db.connect() as con:
        contoh = [row_dict(r) for r in con.execute("SELECT * FROM cek WHERE sumber='contoh' ORDER BY id DESC")]
    return render_template(
        "sistem.html", cfg=settings(), models=inf.CONFIG["models"], best=inf.DEFAULT_MODEL,
        perbandingan=_read_csv("model_comparison.csv"), kesalahan=_read_csv("error_pairs_best_model.csv"),
        split=_read_csv("split_distribution.csv"), pesan=pesan, input_info=inf.CONFIG["input"],
        contoh_total=len(contoh), contoh_benar=sum(1 for r in contoh if r["benar"]),
        contoh_salah=[r for r in contoh if r["benar"] is False][:10],
    )


@app.errorhandler(413)
def terlalu_besar(_):
    return jsonify(error="Fotonya kebesaran, maksimal 15 MB."), 413


if __name__ == "__main__":
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)), debug=False)
