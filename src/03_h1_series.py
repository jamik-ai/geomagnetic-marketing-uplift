"""H1 on daily aggregates: X5 (2018-11-22..2019-03-18) and MTS Kion (2021-03-13..2021-08-22)."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from common import design, fit, perm_p
ctx = pd.read_csv("data/processed/context_daily.csv", index_col=0, parse_dates=True)

# Kion daily aggregates
k = pd.read_csv("data/raw/kion/data_original/interactions.csv", parse_dates=["last_watch_dt"])
kd = k.groupby("last_watch_dt").agg(views=("item_id","size"), users=("user_id","nunique"),
        hours=("total_dur", lambda s: s.sum()/3600), mean_pct=("watched_pct","mean"))
kd.index.name = "date"; kd.to_csv("data/processed/kion_daily.csv")
x = pd.read_csv("data/processed/x5_daily.csv", index_col=0, parse_dates=True).iloc[1:]  # drop 2018-11-21 (32 receipts)

specs = {  # name -> (frame, outcome transform, spline df)
 "X5": (x.join(ctx), {"ln_receipts": np.log(x.receipts), "ln_mean_check": np.log(x.mean_check), "ln_clients": np.log(x.clients)}, 6),
 "Kion": (kd.join(ctx), {"ln_views": np.log(kd.views), "ln_hours": np.log(kd.hours), "ln_users": np.log(kd.users)}, 12)}
W = ["temp", "precip", "pressure"]
rows = []
for src, (df, outs, sdf) in specs.items():
    df = df.dropna(subset=["storm"] + W)
    for oname, y in outs.items():
        y = y.loc[df.index].values
        for col, extra in [("(1) calendar+trend", []), ("(2) +weather", W)]:
            for lags in (0, 3):
                S, ctrl = design(df, sdf, extra, lags=lags); m = fit(y, S, ctrl)
                cum = m.params[1:2+lags].sum(); R = np.zeros(len(m.params)); R[1:2+lags] = 1
                se = float(np.sqrt(R @ m.cov_params() @ R))
                rows.append(dict(source=src, outcome=oname, spec=col, lags=lags, n=len(y), storm_days=int(df.storm.sum()),
                                 b0_pct=100*m.params[1], b0_se=100*m.bse[1], cum_pct=100*cum, cum_se=100*se))
res = pd.DataFrame(rows)
# permutation p-values for full spec, lags=3
for i, r in res[(res.spec == "(2) +weather") & (res.lags == 3)].iterrows():
    df, outs, sdf = specs[r.source]; df = df.dropna(subset=["storm"] + W)
    obs, p = perm_p(outs[r.outcome].loc[df.index].values, df, sdf, W, 3, B=1000)
    res.loc[i, "p_perm"] = p
res.round(3).to_csv("reports/results/h1_series.csv", index=False)
pd.set_option("display.width", 200); print(res.round(2).to_string())
