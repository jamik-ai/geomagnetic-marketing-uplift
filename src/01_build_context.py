"""Daily exogenous context: Kp (GFZ, 3-hourly -> daily), weather (Open-Meteo, mean of cities), RU calendar."""
import json, glob
import pandas as pd, numpy as np, holidays

RAW = "data/raw"
kp = pd.read_csv(f"{RAW}/Kp_ap_since_1932.txt", comment="#", sep=r"\s+", header=None,
                 names=["y","m","d","hh","hhm","days","daysm","Kp","ap","D"])
kp["date"] = pd.to_datetime(dict(year=kp.y, month=kp.m, day=kp.d))
kp = kp[(kp.date >= "2018-01-01") & (kp.date <= "2022-12-31")]
g = kp.groupby("date")
ctx = pd.DataFrame({"kp_max": g.Kp.max(), "kp_avg": g.Kp.mean(), "ap_daily": g.ap.mean()})
ctx["storm"] = (ctx.kp_max >= 4).astype(int)
ctx["storm_g1"] = (ctx.kp_max >= 5).astype(int)

W = []
for f in sorted(glob.glob(f"{RAW}/om_*.json")):
    d = json.load(open(f))
    if "daily" not in d: continue          # rate-limited stub (spb)
    W.append(pd.DataFrame(d["daily"]).assign(city=f.split("om_")[1][:-5]))
W = pd.concat(W)
w = W.groupby("time").mean(numeric_only=True)
w.index = pd.to_datetime(w.index)
w.columns = ["temp", "precip", "pressure", "cloud", "wind"]
ctx = ctx.join(w)
ctx["precip_pos"] = (ctx.precip > 1).astype(int)

ru = holidays.Russia(years=range(2018, 2023))
ctx["holiday"] = [int(d in ru) for d in ctx.index]
ctx["dow"] = ctx.index.dayofweek
ctx["weekend"] = (ctx.dow >= 5).astype(int)
ctx.index.name = "date"
ctx.to_csv("data/processed/context_daily.csv")
print(ctx.shape, "storm days:", ctx.storm.sum(), f"({ctx.storm.mean():.3f})", "G1:", ctx.storm_g1.sum())
print("cities:", sorted(W.city.unique()))
old = pd.read_csv("/home/user/jamik-ai/geomagnetic-client-segmentation/kp.csv", index_col=0, parse_dates=True)
print("max |kp_max diff| vs previous NIR kp.csv:", (old.kp_max - ctx.kp_max).abs().max().round(3),
      "| corr kp_avg:", round(old.kp_avg.corr(ctx.kp_avg), 4))
