"""Bangun SUBSET graf pengetahuan Olimpiade di Neo4j supaya bisa divisualisasikan.

Graf penuh (94 ribu partisipasi) terlalu padat untuk dilihat mata, jadi skrip ini hanya memuat:
  - semua partisipasi kontingen --noc pada --year, ditambah
  - semua partisipasi di cabang --sport pada --year (dari semua negara, supaya terlihat "lawan").

Contoh (PowerShell, dari folder proyek):

    python bangun_graf_neo4j.py `
        --events data/raw/athlete_events.csv `
        --regions data/raw/noc_regions.csv `
        --econ data/processed/ekonomi_negara_olimpiade.csv `
        --noc IDN --year 2016 --sport Badminton `
        --uri bolt://localhost:7688 --password uas12345 --reset
"""
import argparse

import numpy as np
import pandas as pd
from neo4j import GraphDatabase

CYPHER_LOAD = """
UNWIND $rows AS r
MERGE (a:Atlet {id: r.id})
  SET a.nama = r.nama, a.sex = r.sex, a.tinggi_cm = r.height, a.berat_kg = r.weight
MERGE (p:Partisipasi {id: r.pid})
  SET p.medali = r.medal, p.label = r.label, p.umur = r.age, p.tahun = r.year
MERGE (n:Nomor {nama: r.event})
MERGE (c:Cabang {nama: r.sport})
MERGE (k:Kontingen {id: r.kid})
  SET k.noc = r.noc, k.tahun = r.year, k.ukuran_tim = r.team_size,
      k.pdb_per_kapita = r.gdp, k.populasi = r.pop, k.status_ekonomi = r.status
MERGE (g:Negara {noc: r.noc})
  SET g.nama = r.region
MERGE (a)-[:MELAKUKAN]->(p)
MERGE (p)-[:BERTANDING_DI]->(n)
MERGE (n)-[:BAGIAN_DARI]->(c)
MERGE (p)-[:MEWAKILI]->(k)
MERGE (k)-[:BERASAL_DARI]->(g)
"""


def clean(v):
    """Neo4j tidak menerima NaN: ubah ke None."""
    if isinstance(v, (float, np.floating)) and np.isnan(v):
        return None
    if isinstance(v, np.generic):
        return v.item()
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True)
    ap.add_argument("--regions", required=True)
    ap.add_argument("--econ", required=True, help="ekonomi_negara_olimpiade.csv hasil gabung_worldbank.py")
    ap.add_argument("--noc", default="IDN")
    ap.add_argument("--year", type=int, default=2016)
    ap.add_argument("--sport", default="Badminton")
    ap.add_argument("--uri", default="bolt://localhost:7687")
    ap.add_argument("--user", default="neo4j")
    ap.add_argument("--password", required=True)
    ap.add_argument("--reset", action="store_true", help="hapus semua isi database sebelum memuat")
    a = ap.parse_args()

    ev = pd.read_csv(a.events)
    ev = ev[(ev["Season"] == "Summer") & ev["Year"].between(1992, 2016)]

    year_df = ev[ev["Year"] == a.year]
    team_size = year_df.groupby("NOC")["ID"].nunique().rename("team_size")

    sub = year_df[(year_df["NOC"] == a.noc) | (year_df["Sport"] == a.sport)]
    sub = sub.drop_duplicates(["ID", "Event", "Year"]).copy()

    regions = pd.read_csv(a.regions)[["NOC", "region"]]
    econ = pd.read_csv(a.econ)[["NOC", "year", "gdp_per_capita", "population", "status"]]
    sub = (sub.merge(regions, on="NOC", how="left")
              .merge(team_size, on="NOC", how="left")
              .merge(econ, left_on=["NOC", "Year"], right_on=["NOC", "year"], how="left"))

    rows = []
    for r in sub.itertuples(index=False):
        rows.append({
            "id": clean(r.ID), "nama": clean(r.Name), "sex": clean(r.Sex),
            "height": clean(r.Height), "weight": clean(r.Weight), "age": clean(r.Age),
            "pid": f"{r.ID}|{r.Event}|{r.Year}",
            "medal": clean(r.Medal) if isinstance(r.Medal, str) else "Tidak",
            "label": 1 if isinstance(r.Medal, str) else 0,
            "year": clean(r.Year), "event": r.Event, "sport": r.Sport,
            "kid": f"{r.NOC}_{r.Year}", "noc": r.NOC,
            "region": clean(r.region) if isinstance(r.region, str) else r.NOC,
            "team_size": clean(r.team_size),
            "gdp": clean(r.gdp_per_capita), "pop": clean(r.population), "status": clean(r.status),
        })
    print(f"Partisipasi yang dimuat: {len(rows)} | atlet unik: {sub['ID'].nunique()} "
          f"| medali: {sum(r['label'] for r in rows)}")

    driver = GraphDatabase.driver(a.uri, auth=(a.user, a.password))
    with driver.session() as s:
        if a.reset:
            s.run("MATCH (n) DETACH DELETE n")
        for q in ("CREATE CONSTRAINT IF NOT EXISTS FOR (x:Atlet) REQUIRE x.id IS UNIQUE",
                  "CREATE CONSTRAINT IF NOT EXISTS FOR (x:Partisipasi) REQUIRE x.id IS UNIQUE",
                  "CREATE CONSTRAINT IF NOT EXISTS FOR (x:Kontingen) REQUIRE x.id IS UNIQUE",
                  "CREATE CONSTRAINT IF NOT EXISTS FOR (x:Negara) REQUIRE x.noc IS UNIQUE",
                  "CREATE CONSTRAINT IF NOT EXISTS FOR (x:Nomor) REQUIRE x.nama IS UNIQUE",
                  "CREATE CONSTRAINT IF NOT EXISTS FOR (x:Cabang) REQUIRE x.nama IS UNIQUE"):
            s.run(q)
        for i in range(0, len(rows), 500):
            s.run(CYPHER_LOAD, rows=rows[i:i + 500])
        # label tambahan supaya partisipasi peraih medali punya warna sendiri di Neo4j Browser
        s.run("MATCH (p:Partisipasi) WHERE p.label = 1 SET p:Medali")
        for lab in ("Atlet", "Partisipasi", "Nomor", "Cabang", "Kontingen", "Negara"):
            n = s.run(f"MATCH (x:{lab}) RETURN count(x) AS n").single()["n"]
            print(f"  simpul {lab:<12}: {n}")
        n = s.run("MATCH ()-[r]->() RETURN count(r) AS n").single()["n"]
        print(f"  total relasi      : {n}")
    driver.close()


if __name__ == "__main__":
    main()
