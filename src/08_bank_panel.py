"""Bank transactions 2018-01-01..2022-08-15: H1 level, H2 online-vs-offline difference (equivalent to day-FE DiD), MCC-level table (BH-FDR), H3 proxy 2x2."""
import numpy as np, pandas as pd, statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
a = pd.read_parquet("data/raw/bank/daily_mcc_group.parquet"); a["date"] = pd.to_datetime(a.date)
m = a.groupby(["date", "mcc"], as_index=False).agg(n=("n", "sum"), amt=("amt", "sum"))
ctx = pd.read_csv("data/processed/context_daily.csv", index_col=0, parse_dates=True)
ctx["F27"] = ctx.storm.shift(27)
# a priori channel definition (fixed before estimation)
OFF = [5411,5499,5422,5441,5451,5462, 5912, 5541, 4111,4131,4112, 5331,5311,5399,5200,5211, 5651,5691,5641, 5812]
ON  = [5964,5968, 5815,5816,5817,5818, 4816,4899, 5734,7372,7841, 4814]
MIX = [5814]            # fast food / delivery: reported separately
dates = pd.date_range("2018-01-01", "2022-08-15")
def series(codes):
    s = m[m.mcc.isin(codes)].groupby("date").agg(n=("n","sum"), amt=("amt","sum")).reindex(dates).fillna(0)
    s["ticket"] = s.amt / s.n.replace(0, np.nan); return s
S = {"offline": series(OFF), "online": series(ON), "delivery_5814": series(MIX), "all": series(m.mcc.unique())}
df = ctx.reindex(dates)
ym = pd.get_dummies(df.index.to_period("M").astype(str), drop_first=True).astype(float).values
dow = pd.get_dummies(df.index.dayofweek, drop_first=True).astype(float).values
lock = ((df.index >= "2020-03-28") & (df.index <= "2020-05-11")).astype(float)
W = ["temp", "precip", "pressure"]
ctrl = np.column_stack([ym, dow, df.holiday.values, lock] + [df[c].values for c in W])
months = df.index.to_period("M"); idx = {g: np.where(months == g)[0] for g in months.unique()}

def reg(y, Sm, lags=0, hac=14):
    X = sm.add_constant(np.column_stack([Sm] + [ctrl]))
    return sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": hac})
def lagmat(s, lags): return np.column_stack([pd.Series(s).shift(j).fillna(0).values for j in range(lags + 1)])
def perm(y, storm, lags, B=1000, seed=0):
    rng = np.random.default_rng(seed); Sm = lagmat(storm, lags); X0 = sm.add_constant(ctrl)
    obs = np.linalg.lstsq(np.column_stack([X0[:, :1], Sm, X0[:, 1:]]), y, rcond=None)[0][1:2 + lags].sum(); out = []
    for _ in range(B):
        s = storm.copy()
        for ix in idx.values(): s[ix] = rng.permutation(s[ix])
        Sm2 = lagmat(s, lags); out.append(np.linalg.lstsq(np.column_stack([X0[:, :1], Sm2, X0[:, 1:]]), y, rcond=None)[0][1:2 + lags].sum())
    return obs, (np.abs(np.array(out)) >= abs(obs)).mean()
st = df.storm.values.astype(float)
rows = []
def add(label, y, storm=st, lags=0, p=True, **kw):
    mm = reg(y, lagmat(storm, lags)); cum = mm.params[1:2+lags].sum(); R = np.zeros(len(mm.params)); R[1:2+lags] = 1
    se = float(np.sqrt(R @ mm.cov_params() @ R)); pp = perm(y, storm, lags, B=1000)[1] if p else np.nan
    rows.append(dict(outcome=label, lags=lags, beta_pct=100*cum, se_pct=100*se, p_hac=float(mm.pvalues[1]) if lags == 0 else np.nan, p_perm=pp, n=int(len(y)), storm_days=int(storm.sum()), **kw))
for k, s in S.items():
    add(f"ln_tx[{k}]", np.log(s.n.replace(0, np.nan)).values)
    add(f"ln_tx[{k}]", np.log(s.n.replace(0, np.nan)).values, lags=3, p=True)
    add(f"ln_ticket[{k}]", np.log(s.ticket).values)
# H2: online-minus-offline difference series (identical to DiD with day FE and full interactions of controls with the online dummy)
d_n = np.log(S["online"].n) - np.log(S["offline"].n); d_t = np.log(S["online"].ticket) - np.log(S["offline"].ticket)
add("H2 diff: ln_tx[online]-ln_tx[offline]", d_n.values); add("H2 diff: ln_tx[online]-ln_tx[offline]", d_n.values, lags=3)
add("H2 diff: ln_ticket[online]-ln_ticket[offline]", d_t.values)
share = (S["online"].n / (S["online"].n + S["offline"].n)); add("online share (pp)", share.values)
# robustness
ON2 = [c for c in ON if c != 4814]; s2 = series(ON2); add("ln_tx[online excl. 4814 telecom]", np.log(s2.n).values)
add("H2 diff excl. 4814", (np.log(s2.n) - np.log(S["offline"].n)).values)
add("ln_tx[offline], Kp>=5 (G1)", np.log(S["offline"].n).values, storm=df.storm_g1.values.astype(float))
add("ln_tx[online], Kp>=5 (G1)", np.log(S["online"].n).values, storm=df.storm_g1.values.astype(float))
for sh in (364, 365, 371):
    pl = ctx.storm.shift(sh).reindex(dates).fillna(0).values.astype(float)
    add(f"PLACEBO storm shifted {sh}d: ln_tx[offline]", np.log(S["offline"].n).values, storm=pl); add(f"PLACEBO storm shifted {sh}d: H2 diff", d_n.values, storm=pl)
res = pd.DataFrame(rows); res.round(3).to_csv("reports/results/bank_h1_h2.csv", index=False); pd.set_option("display.width", 220); print(res.round(3).to_string())

# MCC-level table with BH-FDR (comparable to previous NIR EDA, but with calendar+weather controls)
tot = m.groupby("mcc").n.sum(); keep = tot[tot >= 20000].index; out = []
for c in keep:
    y = np.log(m[m.mcc == c].set_index("date").n.reindex(dates).replace(0, np.nan)).values
    ok = ~np.isnan(y)
    if ok.sum() < 1000: continue
    X = sm.add_constant(np.column_stack([st, ctrl]))[ok]; mm = sm.OLS(y[ok], X).fit(cov_type="HAC", cov_kwds={"maxlags": 14})
    out.append(dict(mcc=c, n_total=int(tot[c]), beta_pct=100*mm.params[1], se_pct=100*mm.bse[1], p=float(mm.pvalues[1]), channel="online" if c in ON else "offline" if c in OFF else "mixed" if c in MIX else "other"))
t = pd.DataFrame(out); t["q_bh"] = multipletests(t.p, method="fdr_bh")[1]; t["sig_q05"] = t.q_bh < .05
t.sort_values("p").round(4).to_csv("reports/results/bank_mcc_table.csv", index=False)
print("MCC tested:", len(t), "| significant at q<0.05:", int(t.sig_q05.sum())); print(t.sort_values("p").head(15).round(3).to_string())

# H3 proxy 2x2
F = df.F27.values; ok = ~np.isnan(F); rows3 = []
for k in ("offline", "online"):
    y = np.log(S[k].n).values
    f10 = ((F == 1) & (st == 0)).astype(float); f01 = ((F == 0) & (st == 1)).astype(float); f11 = ((F == 1) & (st == 1)).astype(float)
    X = sm.add_constant(np.column_stack([f10, f01, f11, ctrl]))[ok]; mm = sm.OLS(y[ok], X).fit(cov_type="HAC", cov_kwds={"maxlags": 14})
    for j, nm in enumerate(["F=1,S=0", "F=0,S=1", "F=1,S=1"], start=1): rows3.append(dict(outcome=f"ln_tx[{k}]", cell=nm, beta_pct=100*mm.params[j], se_pct=100*mm.bse[j], days=int([f10, f01, f11][j-1][ok].sum())))
y = (np.log(S["online"].n) - np.log(S["offline"].n)).values
X = sm.add_constant(np.column_stack([f10, f01, f11, ctrl]))[ok]; mm = sm.OLS(y[ok], X).fit(cov_type="HAC", cov_kwds={"maxlags": 14})
for j, nm in enumerate(["F=1,S=0", "F=0,S=1", "F=1,S=1"], start=1): rows3.append(dict(outcome="H2 diff online-offline", cell=nm, beta_pct=100*mm.params[j], se_pct=100*mm.bse[j], days=int([f10, f01, f11][j-1][ok].sum())))
r3 = pd.DataFrame(rows3); r3.round(3).to_csv("reports/results/bank_h3_proxy.csv", index=False); print(r3.round(2).to_string())
