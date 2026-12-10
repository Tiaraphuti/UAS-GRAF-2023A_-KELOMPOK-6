"""Gabungkan data ekonomi World Bank ke data atlet (athlete_events) dengan penanganan nilai kosong sesuai proposal.

Aturan penanganan PDB per kapita dan populasi yang kosong (Cleaning / Sumber dataset langkah 6), berurutan:
  1. Tahun terdekat pada negara yang sama, maksimum 4 tahun, mengutamakan tahun SEBELUMNYA,
     dan tidak memakai tahun setelah 2016.  -> econ_metode = "tahun_terdekat"
  2. Negara tanpa data sama sekali: median log(PDB per kapita) dan log(populasi) kelompok wilayah
     World Bank pada tahun yang sama.        -> econ_metode = "median_wilayah"
     (wilayah entitas yang tidak ada di World Bank ditentukan manual di MANUAL_REGION)
  3. Tandai is_econ_imputed = 1 pada nilai hasil imputasi. Baris atlet TIDAK dibuang.

Cara pakai (PowerShell, dari folder proyek; gabung_worldbank.py harus satu folder dengan skrip ini):

    python gabung_ke_athlete.py `
        --gdp-zip data/raw/API_NY.GDP.PCAP.CD_DS2_en_csv_v2_62374.zip `
        --pop-zip data/raw/API_SP.POP.TOTL_DS2_en_csv_v2_58181.zip `
        --events  data/raw/athlete_events.csv `
        --regions data/raw/noc_regions.csv `
        --out     data/processed/athlete_ekonomi_1992_2016.csv `
        --out-kontingen data/processed/ekonomi_kontingen_imputasi.csv
"""
import argparse
import io
import zipfile

import numpy as np
import pandas as pd

from gabung_worldbank import APPROXIMATE, IOC_TO_ISO3

LAST_YEAR = 2016
MAX_GAP = 4

# Wilayah World Bank untuk kode NOC yang TIDAK ada di World Bank (keputusan manual, catat di laporan).
# None = tidak bisa ditentukan wilayahnya, dipakai median seluruh dunia pada tahun yang sama.
MANUAL_REGION = {
    "EUN": "Europe & Central Asia",        # Tim Unifikasi 1992 (bekas Uni Soviet)
    "TCH": "Europe & Central Asia",        # Cekoslowakia
    "IOA": "Europe & Central Asia",        # Atlet Olimpiade Independen (1992: atlet Yugoslavia)
    "TPE": "East Asia & Pacific",          # Taiwan (Chinese Taipei)
    "AHO": "Latin America & Caribbean",    # Antillen Belanda
    "COK": "East Asia & Pacific",          # Kepulauan Cook (Pasifik)
    "ROT": None,                           # Tim Pengungsi 2016: tidak punya wilayah
}

VARS = ("gdp_per_capita", "population")


def read_wb(path):
    """Kembalikan (panjang[iso3, year, value], peta iso3 -> wilayah) hanya untuk NEGARA."""
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        data_name = next(n for n in names if n.startswith("API_") and n.endswith(".csv"))
        meta_name = next(n for n in names if n.startswith("Metadata_Country") and n.endswith(".csv"))
        data = pd.read_csv(io.BytesIO(z.read(data_name)), skiprows=4)
        meta = pd.read_csv(io.BytesIO(z.read(meta_name)))
    meta = meta[meta["Region"].notna()]  # Region kosong = agregat (World, dst.)
    region_map = dict(zip(meta["Country Code"], meta["Region"]))
    data = data[data["Country Code"].isin(region_map)]
    year_cols = [c for c in data.columns if c.isdigit()]
    long = data.melt(id_vars=["Country Code"], value_vars=year_cols, var_name="year", value_name="value")
    long["year"] = long["year"].astype(int)
    long = long.rename(columns={"Country Code": "iso3"})
    return long, region_map


def nearest_year_value(series, year):
    """series: Series indexed by year (hanya nilai tersedia). Cari tahun terdekat, utamakan sebelumnya."""
    for d in range(1, MAX_GAP + 1):
        for y in (year - d, year + d):          # tahun sebelumnya dicoba lebih dulu
            if y <= LAST_YEAR and y in series.index:
                return series[y], y
    return np.nan, None


def build_econ(pairs, wb_gdp, wb_pop, region_map):
    wb = {"gdp_per_capita": wb_gdp, "population": wb_pop}
    obs = {v: {iso: g.dropna().set_index("year")["value"] for iso, g in df.groupby("iso3")} for v, df in wb.items()}

    # median log per (wilayah, tahun) dan median dunia per tahun, dari nilai ASLI World Bank
    med_region, med_world = {}, {}
    for v, df in wb.items():
        d = df.dropna(subset=["value"]).copy()
        d = d[d["year"].between(1992, LAST_YEAR)]
        d["log"] = np.log(d["value"])
        d["region"] = d["iso3"].map(region_map)
        med_region[v] = d.groupby(["region", "year"])["log"].median().to_dict()
        med_world[v] = d.groupby("year")["log"].median().to_dict()

    rows = []
    for r in pairs.itertuples(index=False):
        region = region_map.get(r.iso3) if r.iso3 in region_map else MANUAL_REGION.get(r.NOC)
        rec = {"NOC": r.NOC, "Year": r.year, "iso3": r.iso3, "wb_region": region}
        methods, notes = [], []
        for v in VARS:
            s = obs[v].get(r.iso3)
            val, how = np.nan, "asli"
            if s is not None and r.year in s.index:
                val = s[r.year]
            else:
                if s is not None:
                    val, src_year = nearest_year_value(s, r.year)
                    if not np.isnan(val):
                        how = "tahun_terdekat"
                        notes.append(f"{v}<-{src_year}")
                if np.isnan(val):
                    lg = med_region[v].get((region, r.year))
                    how = "median_wilayah"
                    if lg is None or np.isnan(lg):
                        lg = med_world[v][r.year]
                        how = "median_dunia"
                        notes.append(f"{v}<-median dunia (wilayah tidak diketahui)")
                    val = float(np.exp(lg))
            rec[v] = val
            methods.append(how)
        order = ["asli", "tahun_terdekat", "median_wilayah", "median_dunia"]
        rec["econ_metode"] = max(methods, key=order.index)
        rec["econ_catatan"] = "; ".join(notes)
        rec["is_econ_imputed"] = int(rec["econ_metode"] != "asli")
        rows.append(rec)
    econ = pd.DataFrame(rows)
    econ["log_gdp_per_capita"] = np.log(econ["gdp_per_capita"])
    econ["log_population"] = np.log(econ["population"])
    return econ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gdp-zip", required=True)
    ap.add_argument("--pop-zip", required=True)
    ap.add_argument("--events", required=True, help="athlete_events.csv dari Kaggle")
    ap.add_argument("--regions", required=True, help="noc_regions.csv dari Kaggle")
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-kontingen", default=None, help="opsional: tabel ekonomi per (NOC, tahun) beserta metodenya")
    a = ap.parse_args()

    gdp, region_map = read_wb(a.gdp_zip)
    pop, region_map2 = read_wb(a.pop_zip)
    region_map = {**region_map2, **region_map}

    ev = pd.read_csv(a.events)
    ev = ev[(ev["Season"] == "Summer") & ev["Year"].between(1992, LAST_YEAR)].copy()
    n_before = len(ev)

    pairs = ev[["NOC", "Year"]].drop_duplicates().rename(columns={"Year": "year"})
    pairs["iso3"] = pairs["NOC"].map(lambda n: IOC_TO_ISO3.get(n, APPROXIMATE.get(n, n)))
    econ = build_econ(pairs, gdp, pop, region_map).sort_values(["Year", "NOC"]).reset_index(drop=True)

    regions = pd.read_csv(a.regions)[["NOC", "region"]].rename(columns={"region": "negara"})
    out = (ev.merge(regions, on="NOC", how="left")
             .merge(econ.drop(columns=["iso3"]), on=["NOC", "Year"], how="left"))
    assert len(out) == n_before, "jumlah baris atlet berubah setelah join (seharusnya sama)"
    assert out[["gdp_per_capita", "population"]].notna().all().all(), "masih ada PDB/populasi kosong"
    out.to_csv(a.out, index=False)
    if a.out_kontingen:
        econ.to_csv(a.out_kontingen, index=False)

    print(f"Baris atlet (partisipasi) Musim Panas 1992-{LAST_YEAR}: {n_before} (tidak ada yang dibuang)")
    print(f"Kontingen (NOC, tahun): {len(econ)}\n")
    tabel = pd.DataFrame({
        "kontingen": econ["econ_metode"].value_counts(),
        "baris_atlet": out["econ_metode"].value_counts(),
    }).reindex(["asli", "tahun_terdekat", "median_wilayah", "median_dunia"]).fillna(0).astype(int)
    tabel["persen_baris"] = (tabel["baris_atlet"] / n_before * 100).round(2)
    print(tabel.to_string(), "\n")
    imp = econ[econ["is_econ_imputed"] == 1]
    if len(imp):
        print("Kontingen yang diimputasi (cek dan catat di laporan):")
        print(imp[["NOC", "Year", "econ_metode", "wb_region", "econ_catatan"]].to_string(index=False))
    print(f"\nDisimpan: {a.out}")


if __name__ == "__main__":
    main()
