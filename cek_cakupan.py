"""Hitung berapa baris atlet (dan medali) yang terdampak NOC bermasalah.
Jalankan dari folder proyek:  python cek_cakupan.py
"""
import pandas as pd

e = pd.read_csv("data/raw/athlete_events.csv", usecols=["NOC", "Year", "Season", "Medal"])
e = e[(e["Season"] == "Summer") & e["Year"].between(1992, 2016)]
s = pd.read_csv("data/processed/ekonomi_negara_olimpiade.csv")[["NOC", "year", "status"]]
m = e.merge(s.rename(columns={"year": "Year"}), on=["NOC", "Year"], how="left")
m["medali"] = m["Medal"].notna()

print("Baris partisipasi total:", len(m))
print("\nProporsi baris per status:")
print(m["status"].value_counts(normalize=True).round(4).to_string())

bad = m[m["status"] != "ok"]
tab = bad.groupby(["NOC", "status"]).agg(baris=("NOC", "size"), medali=("medali", "sum")).sort_values("baris", ascending=False)
print("\nNOC bermasalah, diurutkan dari yang paling banyak barisnya:")
print(tab.head(15).to_string())
print(f"\nTotal baris terdampak: {len(bad)} ({len(bad)/len(m):.1%}), berisi {int(bad['medali'].sum())} medali "
      f"dari {int(m['medali'].sum())} ({bad['medali'].sum()/m['medali'].sum():.1%})")
