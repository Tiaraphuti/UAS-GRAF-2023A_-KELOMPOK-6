"""Gabungkan data ekonomi World Bank (PDB per kapita dan populasi) ke daftar NOC Olimpiade.

Contoh pemakaian (PowerShell, dari folder proyek):

    python gabung_worldbank.py `
        --gdp-zip data/raw/API_NY.GDP.PCAP.CD_DS2_en_csv_v2_62374.zip `
        --pop-zip data/raw/API_SP.POP.TOTL_DS2_en_csv_v2_58181.zip `
        --events  data/raw/athlete_events.csv `
        --out     data/processed/ekonomi_negara_olimpiade.csv

Keluaran: satu baris per pasangan (NOC, Year) yang benar-benar ada di Olimpiade Musim Panas 1992-2016,
berisi PDB per kapita, populasi, dan status penggabungan. NOC yang tidak ketemu atau nilainya kosong
dilaporkan di layar supaya tim bisa memutuskan penanganannya (jangan diisi diam-diam).
"""
import argparse
import io
import zipfile

import numpy as np
import pandas as pd

# Kode IOC (dipakai Olimpiade) yang BERBEDA dari kode ISO-3 (dipakai World Bank).
# Kode yang sama di kedua sistem (USA, CHN, JPN, ...) tidak perlu ditulis.
IOC_TO_ISO3 = {
    "ALG": "DZA", "ANG": "AGO", "ANT": "ATG", "ARU": "ABW", "ASA": "ASM", "BAH": "BHS", "BAN": "BGD",
    "BAR": "BRB", "BER": "BMU", "BHU": "BTN", "BIZ": "BLZ", "BOT": "BWA", "BRU": "BRN", "BUL": "BGR",
    "BUR": "BFA", "CAM": "KHM", "CAY": "CYM", "CGO": "COG", "CHA": "TCD", "CHI": "CHL", "CRC": "CRI",
    "CRO": "HRV", "DEN": "DNK", "ESA": "SLV", "FIJ": "FJI", "GAM": "GMB", "GBS": "GNB", "GEQ": "GNQ",
    "GER": "DEU", "GRE": "GRC", "GRN": "GRD", "GUA": "GTM", "GUI": "GIN", "HAI": "HTI", "HON": "HND",
    "INA": "IDN", "IRI": "IRN", "ISV": "VIR", "IVB": "VGB", "KOS": "XKX", "KSA": "SAU", "KUW": "KWT",
    "LAT": "LVA", "LBA": "LBY", "LES": "LSO", "LIB": "LBN", "MAD": "MDG", "MAS": "MYS", "MAW": "MWI",
    "MGL": "MNG", "MON": "MCO", "MRI": "MUS", "MTN": "MRT", "MYA": "MMR", "NCA": "NIC", "NED": "NLD",
    "NEP": "NPL", "NGR": "NGA", "NIG": "NER", "OMA": "OMN", "PAR": "PRY", "PHI": "PHL", "PLE": "PSE",
    "POR": "PRT", "PUR": "PRI", "RSA": "ZAF", "SAM": "WSM", "SEY": "SYC", "SIN": "SGP", "SKN": "KNA",
    "SLO": "SVN", "SOL": "SLB", "SRI": "LKA", "SUD": "SDN", "SUI": "CHE", "TAN": "TZA", "TGA": "TON",
    "TOG": "TGO", "TPE": "TWN", "UAE": "ARE", "URU": "URY", "VAN": "VUT", "VIE": "VNM", "VIN": "VCT",
    "ZAM": "ZMB", "ZIM": "ZWE",
}

# Pemetaan PENDEKATAN untuk entitas yang sudah tidak ada. Ini keputusan metodologis, bukan fakta:
# tulis di laporan bahwa Serbia & Montenegro / Yugoslavia dipetakan ke Serbia.
APPROXIMATE = {"YUG": "SRB", "SCG": "SRB"}


def read_wb_zip(path):
    """Baca zip World Bank, kembalikan DataFrame panjang [iso3, year, value] hanya untuk NEGARA (agregat dibuang)."""
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        data_name = next(n for n in names if n.startswith("API_") and n.endswith(".csv"))
        meta_name = next(n for n in names if n.startswith("Metadata_Country") and n.endswith(".csv"))
        data = pd.read_csv(io.BytesIO(z.read(data_name)), skiprows=4)
        meta = pd.read_csv(io.BytesIO(z.read(meta_name)))
    countries = set(meta.loc[meta["Region"].notna(), "Country Code"])  # Region kosong = agregat (World, dst.)
    data = data[data["Country Code"].isin(countries)]
    year_cols = [c for c in data.columns if c.isdigit()]
    long = data.melt(id_vars=["Country Code"], value_vars=year_cols, var_name="year", value_name="value")
    long["year"] = long["year"].astype(int)
    return long.rename(columns={"Country Code": "iso3"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gdp-zip", required=True)
    ap.add_argument("--pop-zip", required=True)
    ap.add_argument("--events", required=True, help="athlete_events.csv dari Kaggle")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    gdp = read_wb_zip(a.gdp_zip).rename(columns={"value": "gdp_per_capita"})
    pop = read_wb_zip(a.pop_zip).rename(columns={"value": "population"})
    wb = gdp.merge(pop, on=["iso3", "year"], how="outer")

    ev = pd.read_csv(a.events, usecols=["NOC", "Year", "Season"])
    ev = ev[(ev["Season"] == "Summer") & ev["Year"].between(1992, 2016)]
    pairs = ev[["NOC", "Year"]].drop_duplicates().rename(columns={"Year": "year"})

    pairs["iso3"] = pairs["NOC"].map(lambda n: IOC_TO_ISO3.get(n, APPROXIMATE.get(n, n)))
    pairs["mapping_note"] = pairs["NOC"].map(lambda n: "pendekatan (entitas historis)" if n in APPROXIMATE else "")

    out = pairs.merge(wb, on=["iso3", "year"], how="left")
    known = set(wb["iso3"])
    out["status"] = np.where(~out["iso3"].isin(known), "tidak_ada_di_worldbank",
                     np.where(out[["gdp_per_capita", "population"]].isna().any(axis=1), "nilai_kosong", "ok"))
    out["log_gdp_per_capita"] = np.log(out["gdp_per_capita"])
    out["log_population"] = np.log(out["population"])
    out = out.sort_values(["year", "NOC"]).reset_index(drop=True)
    out.to_csv(a.out, index=False)

    print(f"Pasangan (NOC, tahun): {len(out)} | disimpan ke {a.out}")
    print(out["status"].value_counts().to_string())
    for st in ("tidak_ada_di_worldbank", "nilai_kosong"):
        bad = out[out["status"] == st]
        if len(bad):
            print(f"\n[{st}] perlu diputuskan tim:")
            print(bad.groupby("NOC")["year"].apply(lambda s: ", ".join(map(str, sorted(s)))).to_string())


if __name__ == "__main__":
    main()
