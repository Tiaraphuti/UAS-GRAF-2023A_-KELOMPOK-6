"""Feature engineering tingkat Partisipasi (satu baris = 1 atlet x 1 nomor x 1 edisi), sesuai proposal.

Fitur riwayat (prev_participations, prev_medals, prev_medal_share) dihitung dari athlete_events.csv LENGKAP
(Musim Panas 1896-2016) lalu BARU digabung ke data 1992-2016, supaya atlet 1992 tidak tampak seperti pemula.
Semua fitur riwayat hanya memakai edisi SEBELUM edisi yang diprediksi (tidak ada kebocoran data).

Statistik imputasi dan z-score (median/mean/std per cabang dan jenis kelamin) dihitung HANYA dari data latih
(tahun <= 2008), lalu diterapkan ke semua tahun, supaya validasi 2012 dan uji 2016 tidak ikut mempengaruhi.

Pemakaian (PowerShell, dari folder proyek):

    python buat_fitur.py `
        --events data/raw/athlete_events.csv `
        --base   data/processed/athlete_ekonomi_1992_2016.csv `
        --out    data/processed/partisipasi_fitur.csv
"""
import argparse

import numpy as np
import pandas as pd

HOST_NOC = {1992: "ESP", 1996: "USA", 2000: "AUS", 2004: "GRE", 2008: "CHN", 2012: "GBR", 2016: "BRA"}
MEDAL_RANK = {"Gold": 3, "Silver": 2, "Bronze": 1}
TRAIN_MAX = 2008
KEYS = ["Sport", "Sex"]


def fill_group_median(df, col):
    """Isi kosong dengan median per (cabang, jenis kelamin) dari data latih; cadangan: median per jenis kelamin."""
    tr = df[df["Year"] <= TRAIN_MAX]
    med_g = tr.groupby(KEYS)[col].median().rename("_med_g")
    med_s = tr.groupby("Sex")[col].median().rename("_med_s")
    d = df[KEYS].join(med_g, on=KEYS).join(med_s, on="Sex")
    return df[col].fillna(d["_med_g"]).fillna(d["_med_s"]).fillna(tr[col].median())


def zscore_group(df, filled):
    """z-score per (cabang, jenis kelamin) dengan mean/std dari data latih; cadangan: per jenis kelamin."""
    tmp = df[KEYS + ["Year"]].copy()
    tmp["_v"] = filled
    tr = tmp[tmp["Year"] <= TRAIN_MAX]
    g = tr.groupby(KEYS)["_v"].agg(_mu_g="mean", _sd_g="std")
    s = tr.groupby("Sex")["_v"].agg(_mu_s="mean", _sd_s="std")
    tmp = tmp.join(g, on=KEYS).join(s, on="Sex")
    mu = tmp["_mu_g"].fillna(tmp["_mu_s"])
    sd = tmp["_sd_g"].where(tmp["_sd_g"] > 0).fillna(tmp["_sd_s"])
    z = (tmp["_v"] - mu) / sd
    return z.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True, help="athlete_events.csv lengkap")
    ap.add_argument("--base", required=True, help="athlete_ekonomi_1992_2016.csv hasil gabung_ke_athlete.py")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    full = pd.read_csv(a.events)
    full = full[full["Season"] == "Summer"].copy()
    full["is_medal"] = full["Medal"].notna().astype(int)

    # --- riwayat atlet: dari SEMUA edisi musim panas, hanya edisi sebelumnya ---
    ae = (full.groupby(["ID", "Year"], as_index=False).agg(n_medal=("is_medal", "sum"))
              .sort_values(["ID", "Year"]))
    ae["prev_participations"] = ae.groupby("ID").cumcount()
    ae["prev_medals"] = ae.groupby("ID")["n_medal"].cumsum() - ae["n_medal"]
    ae = ae[["ID", "Year", "prev_participations", "prev_medals"]]

    # --- riwayat negara: proporsi medali (satu medali per nomor per negara) pada edisi sebelumnya ---
    med = full[full["is_medal"] == 1].drop_duplicates(["Year", "NOC", "Event", "Medal"])
    total = med.groupby("Year").size()
    cm = med.groupby(["Year", "NOC"]).size().reset_index(name="n")
    cm["share"] = cm["n"] / cm["Year"].map(total)
    years = sorted(full["Year"].unique())
    prev_year = {y: (years[i - 1] if i > 0 else np.nan) for i, y in enumerate(years)}
    cm = cm.rename(columns={"Year": "prev_year", "share": "prev_medal_share"})[["prev_year", "NOC", "prev_medal_share"]]

    # --- data dasar 1992-2016 ---
    base = pd.read_csv(a.base)
    n_rows = len(base)
    base = base.drop_duplicates(["ID", "Event", "Year"]).copy()
    print(f"Partisipasi: {len(base)} (baris awal {n_rows})")

    base["label"] = base["Medal"].notna().astype(int)
    base["medal_rank"] = base["Medal"].map(MEDAL_RANK).fillna(0).astype(int)
    base["is_host"] = (base["Year"].map(HOST_NOC) == base["NOC"]).astype(int)
    base["team_size"] = base.groupby(["Year", "NOC"])["ID"].transform("nunique")
    base["event_size"] = base.groupby(["Year", "Event"])["ID"].transform("size")

    base = base.merge(ae, on=["ID", "Year"], how="left")
    base["prev_year"] = base["Year"].map(prev_year)
    base = (base.merge(cm, on=["prev_year", "NOC"], how="left")
                .drop(columns=["prev_year"]))
    base["prev_medal_share"] = base["prev_medal_share"].fillna(0.0)

    # --- nilai kosong tinggi, berat, usia (statistik dari data latih saja) ---
    base["is_height_missing"] = base["Height"].isna().astype(int)
    base["is_weight_missing"] = base["Weight"].isna().astype(int)
    h = fill_group_median(base, "Height")
    w = fill_group_median(base, "Weight")
    base["height_z"] = zscore_group(base, h)
    base["weight_z"] = zscore_group(base, w)
    base["Age"] = fill_group_median(base, "Age")

    # --- pemeriksaan ---
    assert base["prev_participations"].notna().all(), "ada atlet tanpa riwayat (ID tidak ketemu di data lengkap)"
    first = base[base["prev_participations"] == 0]
    assert (first["prev_medals"] == 0).all(), "atlet debut seharusnya prev_medals = 0"
    assert base[["height_z", "weight_z", "Age"]].notna().all().all()

    keep = ["ID", "Name", "Sex", "Age", "NOC", "negara", "Year", "Sport", "Event", "Medal",
            "label", "medal_rank", "is_host", "prev_participations", "prev_medals", "team_size",
            "prev_medal_share", "event_size", "height_z", "weight_z", "is_height_missing", "is_weight_missing",
            "gdp_per_capita", "population", "log_gdp_per_capita", "log_population", "is_econ_imputed"]
    out = base[keep].sort_values(["Year", "NOC", "ID"])
    out.to_csv(a.out, index=False)

    print(f"Label medali: {out['label'].mean() * 100:.2f}% dari {len(out)} partisipasi")
    print("medal_rank:", out["medal_rank"].value_counts().sort_index().to_dict())
    print(f"Tinggi kosong: {out['is_height_missing'].mean() * 100:.1f}% | berat kosong: {out['is_weight_missing'].mean() * 100:.1f}%")
    print(f"Atlet debut (prev_participations = 0): {(out['prev_participations'] == 0).mean() * 100:.1f}%")
    print("Label per tahun:")
    print(out.groupby("Year")["label"].agg(["size", "mean"]).round(3).to_string())
    print(f"\nDisimpan: {a.out}")


if __name__ == "__main__":
    main()
