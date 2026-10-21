"""H3 mechanism: public attention to geomagnetic storms (ru.wikipedia pageviews) as a moderator of the 'expectation' channel."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, statsmodels.api as sm
ctx = pd.read_csv("data/processed/context_daily.csv", index_col=0, parse_dates=True)
fc = pd.read_csv("data/processed/noaa_forecast_long.csv", parse_dates=["target"]); ctx["pa1"] = fc[fc.h == 1].set_index("target").p_active.reindex(ctx.index)
w = pd.read_csv("data/processed/wiki_ru_pageviews.csv", index_col=0, parse_dates=True)
dates = pd.date_range("2018-01-01", "2022-08-15"); df = ctx.reindex(dates).join(w[["Геомагнитная_буря", "Солнечная_вспышка"]])
ym = pd.get_dummies(dates.to_period("M").astype(str), drop_first=True).astype(float).values; dow = pd.get_dummies(dates.dayofweek, drop_first=True).astype(float).values
base = np.column_stack([ym, dow, df.holiday.values]); 
def resid(y):                                    # attention shock: log views net of month-year, weekday, holiday
    X = sm.add_constant(base); return pd.Series(sm.OLS(y, X).fit().resid, index=dates)
df["A"] = resid(np.log(df["Геомагнитная_буря"].values)); df["A_placebo"] = resid(np.log(df["Солнечная_вспышка"].values))
# does attention respond to storms / forecasts?
rows = []
for nm, col in [("Геомагнитная буря", "A"), ("Солнечная вспышка (плацебо-статья)", "A_placebo")]:
    d = df.dropna(subset=["pa1"]); X = sm.add_constant(np.column_stack([d.storm.values, d.pa1.values / 10])); mm = sm.OLS(d[col].values, X).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
    rows.append(dict(article=nm, b_storm=mm.params[1], se_storm=mm.bse[1], b_forecast_per10=mm.params[2], se_forecast=mm.bse[2]))
att = pd.DataFrame(rows).round(3); att.to_csv("reports/results/attention_response.csv", index=False); print(att.to_string())
# moderation: expectation effect on high- vs low-attention days (top tercile of A)
OFF = [5411,5499,5422,5441,5451,5462,5912,5541,4111,4131,4112,5331,5311,5399,5200,5211,5651,5691,5641,5812]; ON = [5964,5968,5815,5816,5817,5818,4816,4899,5734,7372,7841,4814]
a = pd.read_parquet("data/raw/bank/daily_mcc_group.parquet"); a["date"] = pd.to_datetime(a.date); m = a.groupby(["date", "mcc"], as_index=False).n.sum()
ser = lambda c: np.log(m[m.mcc.isin(c)].groupby("date").n.sum().reindex(dates))
lock = ((dates >= "2020-03-28") & (dates <= "2020-05-11")).astype(float); ctrl = np.column_stack([base, lock, df[["temp", "precip", "pressure"]].values])
d = df.assign(off=ser(OFF), on=ser(ON)); d["diff"] = d.on - d.off; d = d.dropna(subset=["pa1", "A", "off", "temp"])
hi = (d.A >= d.A.quantile(2/3)).astype(float).values; F = (d.pa1.values >= 30).astype(float); S = d.storm.values
ctrl_d = ctrl[[dates.get_loc(i) for i in d.index]]
out = []
for y in ("off", "on", "diff"):
    X = sm.add_constant(np.column_stack([F*(1-S)*hi, F*(1-S)*(1-hi), (1-F)*S, F*S, hi, ctrl_d])); mm = sm.OLS(d[y].values, X).fit(cov_type="HAC", cov_kwds={"maxlags": 14})
    R = np.zeros(len(mm.params)); R[1], R[2] = 1, -1; p = float(mm.wald_test(R.reshape(1, -1), scalar=True).pvalue)
    out.append(dict(outcome=y, expect_highattn=100*mm.params[1], se_hi=100*mm.bse[1], expect_lowattn=100*mm.params[2], se_lo=100*mm.bse[2], physio=100*mm.params[3], se_phys=100*mm.bse[3], p_hi_eq_lo=p, days_hi=int((F*(1-S)*hi).sum()), days_lo=int((F*(1-S)*(1-hi)).sum())))
r = pd.DataFrame(out).round(3); r.to_csv("reports/results/h3_attention_moderation.csv", index=False); print(r.to_string())
