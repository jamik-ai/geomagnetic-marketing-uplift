"""H1 event-study (leads/lags + pre-trend test), permutation p for beta_0, and exploratory H3 2x2 with recurrence-forecast proxy."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, statsmodels.api as sm
from common import design, fit, perm_p
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ctx = pd.read_csv("data/processed/context_daily.csv", index_col=0, parse_dates=True)
# recurrence proxy: 27-day solar rotation (basis of NOAA 27-day outlook); NOT the NOAA forecast archive
full = pd.read_csv("data/processed/context_daily.csv", index_col=0, parse_dates=True)
ctx["F27"] = full.storm.shift(27).reindex(ctx.index)
x = pd.read_csv("data/processed/x5_daily.csv", index_col=0, parse_dates=True).iloc[1:]
kd = pd.read_csv("data/processed/kion_daily.csv", index_col=0, parse_dates=True)
W = ["temp", "precip", "pressure"]
cfg = {"X5": (x.join(ctx).dropna(subset=W), np.log(x.receipts), 6, "ln_receipts"),
       "X5 mean check": (x.join(ctx).dropna(subset=W), np.log(x.mean_check), 6, "ln_mean_check"),
       "Kion views": (kd.join(ctx).dropna(subset=W), np.log(kd.views), 12, "ln_views"),
       "Kion hours": (kd.join(ctx).dropna(subset=W), np.log(kd.hours), 12, "ln_hours")}
ev, p0, h3 = [], [], []
fig, axes = plt.subplots(1, 4, figsize=(13, 2.8), sharex=True)
for ax, (name, (df, y, sdf, _)) in zip(axes, cfg.items()):
    y = y.loc[df.index].values; K = range(-3, 6)
    S = np.column_stack([df.storm.shift(-k).fillna(0).values for k in K])   # storm at t-k -> effect at lag k
    _, ctrl = design(df, sdf, W); m = fit(y, S, ctrl)
    b = m.params[1:1+len(K)]*100; se = m.bse[1:1+len(K)]*100
    lead_idx = [i for i, k in enumerate(K) if k < 0]
    R = np.zeros((len(lead_idx), len(m.params))); 
    for r_, i in enumerate(lead_idx): R[r_, 1+i] = 1
    wt = m.wald_test(R, scalar=True)
    for k, bb, ss in zip(K, b, se): ev.append(dict(source=name, k=k, beta_pct=bb, se_pct=ss, joint_lead_p=float(wt.pvalue)))
    ax.errorbar(list(K), b, yerr=1.96*se, fmt="o", ms=3, capsize=2); ax.axhline(0, c="k", lw=.6); ax.axvline(-.5, c="gray", ls=":", lw=.8)
    ax.set_title(name, fontsize=9); ax.set_xlabel("дни относительно бури")
    obs, p = perm_p(y, df, sdf, W, 0, B=1500); p0.append(dict(source=name, beta0_pct=100*obs, p_perm=p))
    # H3 exploratory 2x2 with F27 proxy
    d3 = df.dropna(subset=["F27"]).copy(); yy = pd.Series(y, index=df.index).loc[d3.index].values
    d3["f10"] = ((d3.F27 == 1) & (d3.storm == 0)).astype(int); d3["f01"] = ((d3.F27 == 0) & (d3.storm == 1)).astype(int); d3["f11"] = ((d3.F27 == 1) & (d3.storm == 1)).astype(int)
    _, c3 = design(d3, sdf, W); X = sm.add_constant(np.column_stack([d3[["f10","f01","f11"]].values, c3]))
    mm = sm.OLS(yy, X).fit(cov_type="HAC", cov_kwds={"maxlags": 7}); 
    for j, nm in enumerate(["F=1,S=0 (ожидание)", "F=0,S=1 (физиология)", "F=1,S=1 (совместно)"], start=1):
        h3.append(dict(source=name, cell=nm, beta_pct=100*mm.params[j], se_pct=100*mm.bse[j], days=int(d3[["f10","f01","f11"]].iloc[:, j-1].sum())))
axes[0].set_ylabel("эффект, %"); plt.tight_layout(); plt.savefig("reports/results/fig_event_study.png", dpi=170)
pd.DataFrame(ev).round(3).to_csv("reports/results/h1_event_study.csv", index=False)
pd.DataFrame(p0).round(3).to_csv("reports/results/h1_perm_beta0.csv", index=False)
pd.DataFrame(h3).round(3).to_csv("reports/results/h3_proxy_2x2.csv", index=False)
e = pd.DataFrame(ev); print(e.groupby("source").joint_lead_p.first().round(3).to_string()); print(pd.DataFrame(p0).round(3).to_string()); print(pd.DataFrame(h3).round(2).to_string())
