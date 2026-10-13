"""Robustness of the Kion engagement effect: winsorised durations, trend flexibility, sample, threshold, placebo."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from common import design, fit, perm_p
ctx = pd.read_csv("data/processed/context_daily.csv", index_col=0, parse_dates=True)
k = pd.read_csv("data/raw/kion/data_original/interactions.csv", parse_dates=["last_watch_dt"])
cap = k.total_dur.quantile(.99); k["dur_w"] = k.total_dur.clip(upper=cap)
d = k.groupby("last_watch_dt").agg(views=("item_id","size"), hours_raw=("total_dur","sum"), hours_w=("dur_w","sum"), med_dur=("total_dur","median"), pct=("watched_pct","mean"))
d["hours_raw"] /= 3600; d["hours_w"] /= 3600; d.index.name = "date"; df = d.join(ctx); W = ["temp","precip","pressure"]
rows = []
def run(label, y, frame, sdf, extra=W, storm="storm", lags=0, B=1000):
    S, c = design(frame, sdf, extra, storm=storm, lags=lags); m = fit(y, S, c)
    obs, p = perm_p(y, frame, sdf, extra, lags, B=B, storm=storm)
    rows.append(dict(spec=label, beta_pct=100*obs, se_pct=100*m.bse[1], p_perm=p, n=len(y), storm_days=int(frame[storm].sum())))
run("ln hours (raw), baseline", np.log(df.hours_raw).values, df, 12)
run("ln hours, durations winsorised at p99", np.log(df.hours_w).values, df, 12)
run("ln median duration per view", np.log(df.med_dur).values, df, 12)
run("mean watched_pct (level, x100 of ln-eq.)", df.pct.values/df.pct.mean(), df, 12)
for s_ in (6, 20): run(f"ln hours w, trend df={s_}", np.log(df.hours_w).values, df, s_)
run("ln hours w, Kp>=5 (G1)", np.log(df.hours_w).values, df, 12, storm="storm_g1")
run("ln hours w, no weather", np.log(df.hours_w).values, df, 12, extra=[])
sub = df.iloc[14:]; run("ln hours w, drop first 14 days", np.log(sub.hours_w).values, sub, 12)
# placebo: storm series shifted by +-365 and 364 days (keeps solar-cycle/season, breaks timing)
for sh in (364, 365, 371):
    f2 = df.copy(); f2["storm_pl"] = ctx.storm.shift(sh).reindex(df.index); f2 = f2.dropna(subset=["storm_pl"])
    run(f"PLACEBO storm shifted {sh}d", np.log(f2.hours_w).values, f2, 12, storm="storm_pl", B=500)
r = pd.DataFrame(rows).round(3); r.to_csv("reports/results/kion_robust.csv", index=False); print(r.to_string())
