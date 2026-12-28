import base64
import io
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from flask import Flask, render_template, request
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__)

data_mobil = joblib.load(BASE_DIR / "model_rf.joblib")
rf = data_mobil["model"]
encoder = data_mobil["encoder"]
evaluasi = data_mobil["evaluasi"]

data_pelanggan = joblib.load(BASE_DIR / "model_agglo.joblib")
jumlah_cluster = int(data_pelanggan["n_clusters"])
linkage = data_pelanggan["linkage"]
scaler = data_pelanggan["scaler"]
nama_cluster = {int(k): v for k, v in data_pelanggan["nama_cluster"].items()}
urutan_cluster = [nama_cluster[i] for i in [3, 1, 2, 0]]

fitur = ["Recency", "Frequency", "Monetary"]
df_rfm_contoh = pd.read_csv(BASE_DIR / "rfm.csv")
nilai_tengah = df_rfm_contoh[fitur].median()

# Hitung rata-rata referensi per cluster dari rfm.csv jika ringkasan di joblib rusak
if "ringkasan" in data_pelanggan and isinstance(data_pelanggan["ringkasan"], pd.DataFrame):
    ringkasan_notebook = data_pelanggan["ringkasan"][fitur]
else:
    _x_ref = scaler.transform(np.log1p(df_rfm_contoh[fitur].values))
    _y_ref = AgglomerativeClustering(n_clusters=jumlah_cluster, linkage=linkage).fit_predict(_x_ref)
    _df_ref = df_rfm_contoh[fitur].copy()
    _df_ref["_cluster"] = _y_ref
    ringkasan_notebook = _df_ref.groupby("_cluster")[fitur].mean()

label = {
    "buying": "Harga Beli",
    "maint": "Biaya Perawatan",
    "doors": "Jumlah Pintu",
    "persons": "Kapasitas Penumpang",
    "lug_boot": "Ukuran Bagasi",
    "safety": "Keamanan",
}

pilihan = {
    "buying": {"low": "Rendah", "med": "Sedang", "high": "Tinggi", "vhigh": "Sangat Tinggi"},
    "maint": {"low": "Rendah", "med": "Sedang", "high": "Tinggi", "vhigh": "Sangat Tinggi"},
    "doors": {"2": "2", "3": "3", "4": "4", "5more": "5 atau Lebih"},
    "persons": {"2": "2 orang", "4": "4 orang", "more": "Lebih dari 4"},
    "lug_boot": {"small": "Kecil", "med": "Sedang", "big": "Besar"},
    "safety": {"low": "Rendah", "med": "Sedang", "high": "Tinggi"},
}

nama_kelas = {"unacc": "Tidak Layak", "acc": "Layak", "good": "Baik", "vgood": "Sangat Baik"}


@app.route("/", methods=["GET", "POST"])
def mobil():
    hasil = None
    probabilitas = {}

    if request.method == "POST":
        input_mobil = [[request.form[kolom] for kolom in pilihan]]
        input_angka = encoder.transform(input_mobil)
        prediksi = rf.predict(input_angka)[0]
        hasil = nama_kelas[prediksi]
        peluang = dict(zip(rf.classes_, rf.predict_proba(input_angka)[0]))
        for kelas in nama_kelas:
            probabilitas[nama_kelas[kelas]] = peluang[kelas]

    return render_template(
        "mobil.html",
        hasil=hasil,
        probabilitas=probabilitas,
        form=request.form,
        pilihan=pilihan,
        label=label,
        evaluasi=evaluasi,
        nama_kelas=nama_kelas,
        jumlah_pohon=rf.n_estimators,
    )


@app.route("/pelanggan", methods=["GET", "POST"])
def pelanggan():
    hasil = None
    error = None

    if request.method == "POST":
        try:
            if request.form["sumber"] == "contoh":
                hasil = proses_data(pd.read_csv(BASE_DIR / "rfm.csv"))
            elif request.files["berkas"].filename == "":
                error = "Pilih file CSV terlebih dahulu"
            else:
                hasil = proses_data(pd.read_csv(request.files["berkas"]))
        except ValueError as e:
            error = str(e)

    return render_template("pelanggan.html", hasil=hasil, error=error, k=jumlah_cluster)


def proses_data(df):
    df = cek_data(df)
    x = scaling(df)

    model = AgglomerativeClustering(n_clusters=jumlah_cluster, linkage=linkage)
    y_cluster = model.fit_predict(x)
    df["Cluster"] = beri_nama_cluster(x, y_cluster)

    file_csv = df.to_csv(index=False).encode()

    return {
        "jumlah": len(df),
        "silhouette": silhouette_score(x, y_cluster),
        "grafik": buat_grafik(x, df["Cluster"].values),
        "ringkasan": buat_ringkasan(df),
        "contoh": df.head(10).to_dict("records"),
        "unduh": base64.b64encode(file_csv).decode(),
    }


def cek_data(df):
    for kolom in fitur:
        if kolom not in df.columns:
            raise ValueError(f"Kolom tidak ada: {kolom}")

    df[fitur] = df[fitur].apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=fitur)

    if (df[fitur] < 0).any().any():
        raise ValueError("Nilai tidak boleh negatif")
    if len(df) <= jumlah_cluster or len(df) > 5000:
        raise ValueError(f"Jumlah data harus {jumlah_cluster + 1} sampai 5000 baris")
    if len(df[fitur].drop_duplicates()) < jumlah_cluster:
        raise ValueError(f"Data harus punya minimal {jumlah_cluster} baris yang berbeda")

    if "CustomerID" not in df.columns:
        df["CustomerID"] = range(1, len(df) + 1)

    return df[["CustomerID"] + fitur].copy()


def scaling(df):
    return scaler.transform(np.log1p(df[fitur].values))


def beri_nama_cluster(x, y_cluster):
    rata_baru = [x[y_cluster == i].mean(axis=0) for i in range(jumlah_cluster)]
    rata_notebook = scaling(ringkasan_notebook)

    selisih = [np.linalg.norm(rata_notebook - rata, axis=1) for rata in rata_baru]
    nomor_baru, nomor_notebook = linear_sum_assignment(selisih)

    nama = {}
    for baru, lama in zip(nomor_baru, nomor_notebook):
        nama[baru] = nama_cluster[lama]

    return np.array([nama[i] for i in y_cluster])


def buat_grafik(x, cluster):
    daftar_grafik = []

    for a, b in [(0, 1), (1, 2), (0, 2)]:
        plt.figure(figsize=(6, 4))

        for nama in urutan_cluster:
            plt.scatter(x[cluster == nama, a], x[cluster == nama, b], s=12, label=nama)

        plt.xlabel(fitur[a])
        plt.ylabel(fitur[b])
        plt.title(f"{fitur[a]} - {fitur[b]}")
        plt.legend()
        plt.tight_layout()

        gambar = io.BytesIO()
        plt.savefig(gambar, format="png", dpi=120)
        plt.close()
        daftar_grafik.append(base64.b64encode(gambar.getvalue()).decode())

    return daftar_grafik


def buat_ringkasan(df):
    ringkasan = df.groupby("Cluster")[fitur].mean()
    ringkasan["Jumlah"] = df["Cluster"].value_counts()
    ringkasan["Karakteristik"] = ringkasan.apply(buat_karakteristik, axis=1)
    ringkasan = ringkasan.reindex(urutan_cluster)

    return ringkasan.reset_index().to_dict("records")


def buat_karakteristik(baris):
    if baris["Recency"] <= nilai_tengah["Recency"]:
        waktu = "Baru Belanja"
    else:
        waktu = "Lama Tidak Belanja"

    if baris["Frequency"] > 5 * nilai_tengah["Frequency"]:
        sering = "Sangat Sering"
    elif baris["Frequency"] > nilai_tengah["Frequency"]:
        sering = "Cukup Sering"
    else:
        sering = "Jarang"

    if baris["Monetary"] > 5 * nilai_tengah["Monetary"]:
        pengeluaran = "Pengeluaran Besar"
    elif baris["Monetary"] > nilai_tengah["Monetary"]:
        pengeluaran = "Pengeluaran Sedang"
    else:
        pengeluaran = "Pengeluaran Kecil"

    return f"{waktu}, {sering}, {pengeluaran}"


if __name__ == "__main__":
    app.run(debug=False)
