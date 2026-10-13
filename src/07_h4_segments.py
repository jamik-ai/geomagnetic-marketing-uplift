"""H4: behavioural segments (fit on client half A, estimate storm response on half B) -> Wald test of equal storm effects."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, statsmodels.api as sm
from sklearn.preprocessing import StandardScaler; from sklearn.decomposition import PCA; from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from common import design
ctx = pd.read_csv("data/processed/context_daily.csv", index_col=0, parse_dates=True)
r = pd.read_parquet("data/raw/x5_receipts.parquet", columns=["client_id","date","total","store","n_items"])
r = r[r.date >= "2018-11-22"]
rng = np.random.default_rng(0); cl = r.client_id.unique(); half = pd.Series(rng.random(len(cl)) < .5, index=cl)
r["A"] = r.client_id.map(half)
f = r.groupby("client_id").agg(n_rec=("date","size"), n_days=("date","nunique"), spend=("total","sum"), mean_check=("total","mean"), n_store=("store","nunique"), items=("n_items","mean"))
f["wk"] = r.assign(w=r.date.dt.dayofweek >= 5).groupby("client_id").w.mean(); f["cv_check"] = r.groupby("client_id").total.std().fillna(0) / f.mean_check
Z = np.log1p(f.clip(lower=0)); A = half.reindex(f.index).values
sc = StandardScaler().fit(Z[A]); pca = PCA(5, random_state=0).fit(sc.transform(Z[A]))
Za = pca.transform(sc.transform(Z[A])); samp = rng.choice(len(Za), 20000, replace=False)
best = max(((k, silhouette_score(Za[samp], KMeans(k, n_init=5, random_state=0).fit_predict(Za[samp]))) for k in (2,3,4)), key=lambda t: t[1])
print("silhouette by k:", [(k, round(silhouette_score(Za[samp], KMeans(k, n_init=5, random_state=0).fit_predict(Za[samp])), 3)) for k in (2,3,4)])
K = 3; km = KMeans(K, n_init=10, random_state=0).fit(Za)
lab = pd.Series(km.predict(pca.transform(sc.transform(Z))), index=f.index)
prof = f.assign(seg=lab, A=A).groupby("seg").agg(share=("n_rec", "size"), n_rec=("n_rec","mean"), spend=("spend","mean"), mean_check=("mean_check","mean"), n_store=("n_store","mean"))
prof["share"] /= prof.share.sum()
# estimate on half B only
rb = r[~r.A].assign(seg=lambda d: d.client_id.map(lab))
daily = rb.groupby(["seg","date"]).agg(rec=("total","size"), chk=("total","mean")).reset_index()
# order segments by mean check for stable naming
order = prof.sort_values("mean_check").index.tolist(); name = {order[0]: "S1 (малый чек)", order[1]: "S2 (средний чек)", order[2]: "S3 (крупный чек)"}
W = ["temp","precip","pressure"]; out = []
for outcome, lab_ in [("rec", "ln_receipts"), ("chk", "ln_mean_check")]:
    X_rows, y_all, grp, dts = [], [], [], []
    for gi, s in enumerate(order):
        dd = daily[daily.seg == s].set_index("date").join(ctx).dropna(subset=W + ["storm"]); S_, c_ = design(dd, 6, W)
        blk = np.zeros((len(dd), K)); blk[:, gi] = S_[:, 0]; ctrlblk = np.zeros((len(dd), c_.shape[1] * K + K)); ctrlblk[:, gi*c_.shape[1]:(gi+1)*c_.shape[1]] = c_; ctrlblk[:, K*c_.shape[1] + gi] = 1
        X_rows.append(np.column_stack([blk, ctrlblk])); y_all.append(np.log(dd[outcome]).values); dts.append(dd.index.values)
    X = np.vstack(X_rows); y = np.concatenate(y_all); dts = np.concatenate(dts)
    m = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(dts)[0]})
    R = np.zeros((K-1, X.shape[1])); R[0,0], R[0,1] = 1, -1; R[1,1], R[1,2] = 1, -1
    wt = m.wald_test(R, scalar=True)
    for gi, s in enumerate(order): out.append(dict(outcome=lab_, segment=name[s], beta_pct=100*m.params[gi], se_pct=100*m.bse[gi], wald_p_equal=float(wt.pvalue)))
res = pd.DataFrame(out).round(3); res.to_csv("reports/results/h4_segments.csv", index=False)
prof.rename(index=name).round(3).to_csv("reports/results/h4_segment_profiles.csv"); print(prof.rename(index=name).round(3)); print(res.to_string())
