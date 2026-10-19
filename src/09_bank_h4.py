"""H4 on bank clients: behavioural segmentation (autoencoder+K-means vs K-means, fit on client half A) and storm response on half B."""
import numpy as np, pandas as pd, statsmodels.api as sm
from sklearn.preprocessing import StandardScaler; from sklearn.cluster import KMeans; from sklearn.neural_network import MLPRegressor
from sklearn.metrics import silhouette_score, davies_bouldin_score
exec(open("src/08_bank_panel.py").read().split("def reg(")[0].split("a = pd.read_parquet")[0])  # imports only
ON = [5964,5968,5815,5816,5817,5818,4816,4899,5734,7372,7841,4814]
OFF = [5411,5499,5422,5441,5451,5462,5912,5541,4111,4131,4112,5331,5311,5399,5200,5211,5651,5691,5641,5812]
FOOD = {5411,5499,5422,5441,5451,5462,5812,5814}; TRAV = {4111,4121,4131,4112,5541,4784}
F = "data/raw/bank/x/transact_18_22.csv"; U = ["client","date","amt","mcc"]
parts = []
for ch in pd.read_csv(F, usecols=U, chunksize=3_000_000):
    ch["wk"] = pd.to_datetime(ch.date).dt.dayofweek >= 5
    ch["on"] = ch.mcc.isin(ON); ch["food"] = ch.mcc.isin(FOOD); ch["trav"] = ch.mcc.isin(TRAV); ch["cash"] = ch.mcc.isin([6011, 6012]); ch["ln"] = np.log1p(ch.amt.clip(lower=0))
    ch["d"] = ch.date.str[:10]
    parts.append(ch.groupby("client").agg(n=("amt","size"), amt=("amt","sum"), on=("on","sum"), food=("food","sum"), trav=("trav","sum"), cash=("cash","sum"), wk=("wk","sum"), lsum=("ln","sum"), lsq=("ln", lambda s: (s**2).sum())).join(ch.groupby("client").d.nunique().rename("nd")))
c = pd.concat(parts).groupby(level=0).sum()
print("clients:", len(c), "| tx per client median", c.n.median())
f = pd.DataFrame({"ln_n": np.log1p(c.n), "ln_amt": np.log1p(c.amt.clip(lower=0)), "ticket": np.log1p((c.amt / c.n).clip(lower=0)), "ln_days": np.log1p(c.nd),
                  "sh_on": c.on / c.n, "sh_food": c.food / c.n, "sh_trav": c.trav / c.n, "sh_cash": c.cash / c.n, "sh_wk": c.wk / c.n})
f["cv"] = np.sqrt(np.maximum(c.lsq / c.n - (c.lsum / c.n) ** 2, 0))
rng = np.random.default_rng(0); A = rng.random(len(f)) < .5
sc = StandardScaler().fit(f[A]); Z = sc.transform(f)
# autoencoder 9 -> 16 -> 4 -> 16 -> 9 (MLP trained to reconstruct); latent = 4-d bottleneck
ae = MLPRegressor(hidden_layer_sizes=(16, 4, 16), activation="relu", max_iter=200, random_state=0, early_stopping=True).fit(Z[A][:100000], Z[A][:100000])
def enc(X):
    h = X
    for W_, b_ in list(zip(ae.coefs_, ae.intercepts_))[:2]: h = np.maximum(h @ W_ + b_, 0)
    return h
La = enc(Z[A]); samp = np.arange(len(La))
k0 = KMeans(3, n_init=5, random_state=0).fit(Z[A]); k1 = KMeans(3, n_init=5, random_state=0).fit(La)
qual = pd.DataFrame({"method": ["K-means (признаки)", "Автоэнкодер + K-means"],
    "silhouette": [silhouette_score(Z[A][samp], k0.labels_[samp]), silhouette_score(La[samp], k1.labels_[samp])],
    "davies_bouldin": [davies_bouldin_score(Z[A][samp], k0.labels_[samp]), davies_bouldin_score(La[samp], k1.labels_[samp])]}); print(qual.round(3)); qual.round(3).to_csv("reports/results/bank_h4_cluster_quality.csv", index=False)
seg = pd.Series(k1.predict(enc(Z)), index=f.index)
prof = f.assign(seg=seg).groupby("seg").agg(share=("ln_n","size"), n_tx=("ln_n", lambda s: np.expm1(s).mean()), sh_on=("sh_on","mean"), sh_food=("sh_food","mean"), sh_trav=("sh_trav","mean"), sh_cash=("sh_cash","mean"), ticket=("ticket", lambda s: np.expm1(s).mean()))
prof["share"] /= prof.share.sum(); prof.round(3).to_csv("reports/results/bank_h4_profiles.csv"); print(prof.round(3))
# pass 2: segment x day aggregates, half B clients only
Bset = pd.Series(~A, index=f.index); rows = []
for ch in pd.read_csv(F, usecols=U, chunksize=3_000_000):
    ch = ch[ch.client.map(Bset).fillna(False)]; ch["seg"] = ch.client.map(seg)
    ch["ch"] = np.where(ch.mcc.isin(ON), "on", np.where(ch.mcc.isin(OFF), "off", "oth")); ch["date"] = ch.date.str[:10]
    rows.append(ch.groupby(["seg", "date", "ch"]).agg(n=("amt","size")).reset_index())
d = pd.concat(rows).groupby(["seg", "date", "ch"], as_index=False).n.sum(); d["date"] = pd.to_datetime(d.date); d.to_parquet("data/raw/bank/segday.parquet")
dates = pd.date_range("2018-01-01", "2022-08-15"); ctx = pd.read_csv("data/processed/context_daily.csv", index_col=0, parse_dates=True).reindex(dates)
ym = pd.get_dummies(dates.to_period("M").astype(str), drop_first=True).astype(float).values; dow = pd.get_dummies(dates.dayofweek, drop_first=True).astype(float).values
lock = ((dates >= "2020-03-28") & (dates <= "2020-05-11")).astype(float); ctrl = np.column_stack([ym, dow, ctx.holiday.values, lock, ctx[["temp","precip","pressure"]].values]); st = ctx.storm.values.astype(float)
K = 3; out = []
for chn in ("off", "on"):
    X_, y_, g_ = [], [], []
    for gi in range(K):
        s = d[(d.seg == gi) & (d.ch == chn)].set_index("date").n.reindex(dates)
        y = np.log(s.replace(0, np.nan)).values; ok = ~np.isnan(y)
        blk = np.zeros((len(dates), K)); blk[:, gi] = st; cb = np.zeros((len(dates), ctrl.shape[1] * K + K)); cb[:, gi*ctrl.shape[1]:(gi+1)*ctrl.shape[1]] = ctrl; cb[:, K*ctrl.shape[1] + gi] = 1
        X_.append(np.column_stack([blk, cb])[ok]); y_.append(y[ok]); g_.append(np.where(ok)[0])
    X = np.vstack(X_); y = np.concatenate(y_); grp = np.concatenate(g_)
    mm = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": grp})
    R = np.zeros((K-1, X.shape[1])); R[0,0], R[0,1] = 1, -1; R[1,1], R[1,2] = 1, -1; wt = mm.wald_test(R, scalar=True)
    for gi in range(K): out.append(dict(channel=chn, seg=gi, beta_pct=100*mm.params[gi], se_pct=100*mm.bse[gi], wald_p_equal=float(wt.pvalue)))
r = pd.DataFrame(out); r.round(3).to_csv("reports/results/bank_h4_segments.csv", index=False); print(r.round(3).to_string())
