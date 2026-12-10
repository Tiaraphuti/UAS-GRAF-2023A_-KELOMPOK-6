"""Exploratory Network Analysis (ENA) untuk graf Atlet-Partisipasi-Nomor-Cabang-Kontingen-Negara.

Hanya butuh pandas, numpy, matplotlib, networkx (tanpa PyTorch). Membaca partisipasi_fitur.csv dan membuat:
  1. statistik derajat tiap relasi (+ gambar distribusi derajat),
  2. homofili / heterofili label medali lewat tetangga 2 langkah (nomor, kontingen, atlet),
  3. centrality pada jaringan kontingen-nomor edisi tertentu (default 2016),
  4. temuan deskriptif: tuan rumah, ukuran kontingen, ukuran nomor, imputasi ekonomi.

Pemakaian (PowerShell, dari folder proyek):

    python ena_graf.py --data data/processed/partisipasi_fitur.csv --outdir data/processed/ena
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd


def ringkas(s):
    return pd.Series({"min": s.min(), "median": s.median(), "rata2": round(s.mean(), 2),
                      "p90": s.quantile(0.9), "maks": s.max()})


def homofili(df, kelompok):
    """Proporsi pasangan (berarah) partisipasi sekelompok yang label medalinya SAMA.
    Kelompok = tetangga 2 langkah lewat simpul perantara (nomor / kontingen / atlet)."""
    g = df.groupby(kelompok)["label"].agg(n="size", m="sum")
    g = g[g["n"] > 1]
    n, m = g["n"], g["m"]
    sama = (m * (m - 1) + (n - m) * (n - m - 1)).sum()
    total = (n * (n - 1)).sum()
    return sama / total, int(total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--year", type=int, default=2016, help="edisi untuk analisis centrality")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    d = pd.read_csv(a.data)
    d["kid"] = d["NOC"] + "_" + d["Year"].astype(str)
    p = d["label"].mean()
    print(f"Partisipasi: {len(d)} | label medali: {p * 100:.2f}%\n")

    # ---------------- 1. Derajat tiap relasi ----------------
    derajat = {
        "Atlet -> jumlah partisipasi": d.groupby("ID").size(),
        "Nomor -> jumlah partisipasi (semua edisi)": d.groupby("Event").size(),
        "Kontingen -> jumlah partisipasi": d.groupby("kid").size(),
        "Negara -> jumlah kontingen (edisi)": d.groupby("NOC")["Year"].nunique(),
        "Cabang -> jumlah nomor": d.groupby("Sport")["Event"].nunique(),
    }
    tab = pd.DataFrame({k: ringkas(v) for k, v in derajat.items()}).T
    print("== 1. Statistik derajat (tetangga tiap jenis simpul) ==")
    print(tab.to_string(), "\n")
    tab.to_csv(os.path.join(a.outdir, "statistik_derajat.csv"))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for axi, (judul, s) in zip(ax, list(derajat.items())[:3]):
        axi.hist(s.values, bins=np.unique(np.logspace(0, np.log10(max(s.max(), 2)), 30).astype(int)))
        axi.set_xscale("log")
        axi.set_yscale("log")
        axi.set_title(judul, fontsize=10)
        axi.set_xlabel("derajat (skala log)")
        axi.set_ylabel("jumlah simpul (skala log)")
    fig.suptitle("Distribusi derajat: sangat timpang (heavy-tailed)")
    fig.tight_layout()
    fig.savefig(os.path.join(a.outdir, "distribusi_derajat.png"), dpi=200)
    plt.close(fig)

    # ---------------- 2. Homofili / heterofili label ----------------
    dasar = p ** 2 + (1 - p) ** 2
    baris = []
    for nama, kel in [("lawan: nomor yang sama (semua edisi)", ["Event"]),
                      ("lawan: nomor yang sama pada edisi yang sama", ["Event", "Year"]),
                      ("rekan: kontingen yang sama", ["kid"]),
                      ("atlet yang sama (partisipasi lain)", ["ID"])]:
        h, n_pair = homofili(d, kel)
        baris.append({"tetangga 2 langkah": nama, "homofili": round(h, 4),
                      "heterofili": round(1 - h, 4), "jumlah pasangan": n_pair})
    hom = pd.DataFrame(baris)
    print("== 2. Homofili label medali (pembanding acak: %.4f) ==" % dasar)
    print(hom.to_string(index=False), "\n")
    hom.to_csv(os.path.join(a.outdir, "homofili.csv"), index=False)

    # ---------------- 3. Centrality jaringan kontingen-nomor ----------------
    s = d[d["Year"] == a.year]
    G = nx.Graph()
    for (kid, ev), n in s.groupby(["kid", "Event"]).size().items():
        G.add_edge("K:" + kid, "N:" + ev, weight=int(n))
    kont = [x for x in G if x.startswith("K:")]
    deg = nx.degree_centrality(G)
    btw = nx.betweenness_centrality(G)
    cen = pd.DataFrame({"kontingen": [k[2:] for k in kont],
                        "nomor_diikuti": [G.degree(k) for k in kont],
                        "degree_centrality": [round(deg[k], 4) for k in kont],
                        "betweenness": [round(btw[k], 4) for k in kont]})
    medali = s.groupby("kid")["label"].sum()
    cen["partisipasi_medali"] = cen["kontingen"].map(medali).fillna(0).astype(int)
    cen = cen.sort_values("betweenness", ascending=False)
    print(f"== 3. Centrality jaringan kontingen-nomor {a.year} ({len(kont)} kontingen, {len(G) - len(kont)} nomor) ==")
    print(cen.head(10).to_string(index=False))
    r = cen[["nomor_diikuti", "betweenness", "partisipasi_medali"]].corr(method="spearman")["partisipasi_medali"]
    print(f"Korelasi Spearman dengan jumlah partisipasi medali: nomor_diikuti={r['nomor_diikuti']:.2f}, "
          f"betweenness={r['betweenness']:.2f}\n")
    cen.to_csv(os.path.join(a.outdir, f"centrality_kontingen_{a.year}.csv"), index=False)

    fig, axc = plt.subplots(figsize=(6, 4.5))
    axc.scatter(cen["nomor_diikuti"], cen["partisipasi_medali"], s=14, alpha=0.7)
    axc.set_xlabel("jumlah nomor yang diikuti (derajat kontingen)")
    axc.set_ylabel("jumlah partisipasi meraih medali")
    axc.set_title(f"Kontingen {a.year}: keluasan jaringan vs medali")
    fig.tight_layout()
    fig.savefig(os.path.join(a.outdir, f"derajat_vs_medali_{a.year}.png"), dpi=200)
    plt.close(fig)

    # ---------------- 4. Temuan deskriptif ----------------
    print("== 4. Temuan deskriptif (persentase partisipasi meraih medali) ==")
    print(d.groupby("is_host")["label"].agg(["size", "mean"]).rename(index={0: "bukan tuan rumah", 1: "tuan rumah"}).round(4).to_string())
    for kol, nama in [("team_size", "ukuran kontingen"), ("event_size", "ukuran nomor")]:
        kuant = pd.qcut(d[kol], 5, duplicates="drop")
        print(f"\nper kuantil {nama}:")
        print(d.groupby(kuant, observed=True)["label"].agg(["size", "mean"]).round(4).to_string())
    print("\nper status imputasi ekonomi:")
    print(d.groupby("is_econ_imputed")["label"].agg(["size", "mean"]).round(4).to_string())
    top = d.groupby("NOC")["label"].agg(["size", "sum", "mean"]).sort_values("sum", ascending=False).head(10)
    print("\n10 negara dengan partisipasi medali terbanyak:")
    print(top.round(3).to_string())
    print(f"\nSemua tabel dan gambar disimpan di: {a.outdir}")


if __name__ == "__main__":
    main()
