"""H3 with the real NOAA SWPC forecast (RSGA reports): 2x2 'forecast x fact' and continuous forecast probability controlling for the realised storm."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, statsmodels.api as sm
from common import design
ctx = pd.read_csv("data/processed/context_daily.csv", index_col=0, parse_dates=True)
fc = pd.read_csv("data/processed/noaa_forecast_long.csv", parse_dates=["issue", "target"])
def fseries(h): return fc[fc.h == h].set_index("target").p_active.reindex(ctx.index)
ctx["pa1"] = fseries(1); ctx["pa2"] = fseries(2)
a = pd.read_parquet("data/raw/bank/daily_mcc_group.parquet"); a["date"] = pd.to_datetime(a.date); m = a.groupby(["date", "mcc"], as_index=False).n.sum()
OFF = [5411,5499,5422,5441,5451,5462,5912,5541,4111,4131,4112,5331,5311,5399,5200,5211,5651,5691,5641,5812]; ON = [5964,5968,5815,5816,5817,5818,4816,4899,5734,7372,7841,4814]
dates = pd.date_range("2018-01-01", "2022-08-15")
ser = lambda c: m[m.mcc.isin(c)].groupby("date").n.sum().reindex(dates)
bank = pd.DataFrame({"off": np.log(ser(OFF)), "on": np.log(ser(ON))}); bank["diff"] = bank.on - bank.off
x5 = pd.read_csv("data/processed/x5_daily.csv", index_col=0, parse_dates=True).iloc[1:]; kd = pd.read_csv("data/processed/kion_daily.csv", index_col=0, parse_dates=True)
W = ["temp", "precip", "pressure"]
def bank_ctrl(df):
    ym = pd.get_dummies(df.index.to_period("M").astype(str), drop_first=True).astype(float).values; dow = pd.get_dummies(df.index.dayofweek, drop_first=True).astype(float).values
    lock = ((df.index >= "2020-03-28") & (df.index <= "2020-05-11")).astype(float)
    return np.column_stack([ym, dow, df.holiday.values, lock] + [df[c].values for c in W])
jobs = {"Банк: офлайн, ln операций": (ctx.reindex(dates).join(bank[["off"]]), "off", "bank"), "Банк: онлайн, ln операций": (ctx.reindex(dates).join(bank[["on"]]), "on", "bank"),
        "Банк: онлайн − офлайн": (ctx.reindex(dates).join(bank[["diff"]]), "diff", "bank"),
        "X5: ln чеков": (x5.join(ctx).assign(y=np.log(x5.receipts)), "y", 6), "X5: ln среднего чека": (x5.join(ctx).assign(y=np.log(x5.mean_check)), "y", 6),
        "Kion: ln часов": (kd.join(ctx).assign(y=np.log(kd.hours)), "y", 12), "Kion: ln просмотров": (kd.join(ctx).assign(y=np.log(kd.views)), "y", 12)}
rows, cont = [], []
for name, (df, ycol, kind) in jobs.items():
    df = df.dropna(subset=["pa1", "storm"] + W + [ycol]); y = df[ycol].values; st = df.storm.values
    ctrl = bank_ctrl(df) if kind == "bank" else design(df, kind, W)[1]
    for thr in (20, 30, 40):
        F = (df.pa1.values >= thr).astype(float); c = {"f10": F * (1 - st), "f01": (1 - F) * st, "f11": F * st}
        X = sm.add_constant(np.column_stack([c["f10"], c["f01"], c["f11"], ctrl])); mm = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 14 if kind == "bank" else 7})
        R1 = np.zeros(len(mm.params)); R1[3], R1[1], R1[2] = 1, -1, -1; add = float(mm.wald_test(R1.reshape(1, -1), scalar=True).pvalue)   # b11 = b10 + b01
        R2 = np.zeros(len(mm.params)); R2[1], R2[2] = 1, -1; ne = float(mm.wald_test(R2.reshape(1, -1), scalar=True).pvalue)                  # b10 = b01
        for j, k in enumerate(["f10", "f01", "f11"], start=1):
            rows.append(dict(outcome=name, thr=thr, cell=k, beta_pct=100*mm.params[j], se_pct=100*mm.bse[j], days=int(c[k].sum()), p_additive=add, p_expect_eq_physio=ne))
    # continuous: S_t + P(Active)/10 (info effect holding the realised storm fixed)
    X = sm.add_constant(np.column_stack([st, df.pa1.values / 10, ctrl])); mm = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 14 if kind == "bank" else 7})
    cont.append(dict(outcome=name, b_storm_pct=100*mm.params[1], se_storm=100*mm.bse[1], b_pforecast_per10pp_pct=100*mm.params[2], se_pf=100*mm.bse[2], p_pf=float(mm.pvalues[2]), n=len(y)))
r = pd.DataFrame(rows); r.round(3).to_csv("reports/results/h3_noaa_2x2.csv", index=False); c = pd.DataFrame(cont); c.round(3).to_csv("reports/results/h3_noaa_continuous.csv", index=False)
pd.set_option("display.width", 220); print(r[r.thr == 30].round(2).to_string()); print(c.round(3).to_string())
print(r[r.thr != 30][["outcome","thr","cell","beta_pct","se_pct","days"]].round(2).to_string())
