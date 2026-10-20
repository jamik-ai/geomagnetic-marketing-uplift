"""Parse NOAA SWPC RSGA daily reports (issued 22:00 UTC on day d) -> forecast for d+1, d+2, d+3 and evaluate forecast skill vs. realised Kp."""
import re, glob, os
import numpy as np, pandas as pd
rows = []
for f in sorted(glob.glob("data/raw/noaa_rsga/*RSGA.txt")):
    d = pd.to_datetime(os.path.basename(f)[:8]); t = open(f, errors="ignore").read()
    m = re.search(r"VI\.\s+Geomagnetic Activity Probabilities.*?A\.\s+Middle Latitudes\s+Active\s+(\d+)/(\d+)/(\d+)\s+Minor Storm\s+(\d+)/(\d+)/(\d+)\s+Major-severe storm\s+(\d+)/(\d+)/(\d+)", t, re.S)
    ap = re.search(r"Predicted Afr/Ap.*?\s(\d+)/(\d+)-(\d+)/(\d+)-(\d+)/(\d+)", t)
    if not m: continue
    v = list(map(int, m.groups()))
    for h in (1, 2, 3):
        rows.append(dict(issue=d, target=d + pd.Timedelta(days=h), h=h, p_active=v[h-1], p_minor=v[3+h-1], p_major=v[6+h-1],
                         ap_pred=int(ap.group(2*h)) if ap else np.nan))
fc = pd.DataFrame(rows); fc.to_csv("data/processed/noaa_forecast_long.csv", index=False)
ctx = pd.read_csv("data/processed/context_daily.csv", index_col=0, parse_dates=True)
x = fc.merge(ctx[["kp_max", "storm", "ap_daily"]], left_on="target", right_index=True)
print("reports parsed:", fc.issue.nunique(), "| coverage", fc.issue.min().date(), fc.issue.max().date(), "| target-days with h=1:", (fc.h == 1).sum())
from sklearn.metrics import roc_auc_score
out = []
for h in (1, 2, 3):
    s = x[x.h == h]
    for name, col in [("P(Active), mid-lat", "p_active"), ("P(Active+Minor+Major)", None), ("Predicted Ap", "ap_pred")]:
        sc = s.p_active + s.p_minor + s.p_major if col is None else s[col]
        ok = sc.notna(); auc = roc_auc_score(s.storm[ok], sc[ok])
        out.append(dict(h=h, score=name, auc_vs_storm=auc, n=int(ok.sum()), storm_rate=s.storm.mean()))
    for thr in (30, 50, 70):
        pred = (s.p_active >= thr).astype(int); tp = ((pred == 1) & (s.storm == 1)).sum()
        out.append(dict(h=h, score=f"P(Active)>={thr}%", auc_vs_storm=np.nan, n=len(s), storm_rate=s.storm.mean(), flagged_days=int(pred.sum()), precision=tp / max(pred.sum(), 1), recall=tp / s.storm.sum()))
r = pd.DataFrame(out); r.round(3).to_csv("reports/results/noaa_forecast_skill.csv", index=False); pd.set_option("display.width", 200); print(r.round(3).to_string())
