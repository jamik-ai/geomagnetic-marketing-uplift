"""H5: uplift targeting on the X5 RetailHero randomized experiment (200,039 clients)."""
import numpy as np, pandas as pd, lightgbm as lgb, warnings; warnings.filterwarnings("ignore")
from sklearn.model_selection import StratifiedKFold
from sklift.metrics import qini_auc_score, uplift_auc_score, uplift_at_k, qini_curve, uplift_curve
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

u = pd.read_csv("data/raw/x5_uplift_train.csv.gz"); c = pd.read_csv("data/raw/x5_clients.csv.gz", parse_dates=["first_issue_date","first_redeem_date"])
r = pd.read_parquet("data/raw/x5_receipts.parquet", columns=["client_id","date","total","store","n_items"])
END = pd.Timestamp("2019-03-18")
g = r.groupby("client_id").agg(n_rec=("date","size"), n_days=("date","nunique"), spend=("total","sum"), mean_check=("total","mean"),
        last=("date","max"), first=("date","min"), n_store=("store","nunique"), items=("n_items","mean"))
g["recency"] = (END - g["last"]).dt.days; g["span"] = (g["last"] - g["first"]).dt.days
g["wk_share"] = r.assign(w=(r.date.dt.dayofweek >= 5)).groupby("client_id").w.mean()
d = u.merge(c, on="client_id", how="left").merge(g.drop(columns=["last","first"]), on="client_id", how="left")
d["gender"] = d.gender.map({"F": 0, "M": 1, "U": 2}); d["age"] = d.age.where(d.age.between(14, 100))
d["tenure"] = (END - d.first_issue_date).dt.days; d["redeem_lag"] = (d.first_redeem_date - d.first_issue_date).dt.days
d["never_redeemed"] = d.first_redeem_date.isna().astype(int)
X = d[["age","gender","tenure","redeem_lag","never_redeemed","n_rec","n_days","spend","mean_check","n_store","items","recency","span","wk_share"]]
T, Y = d.treatment_flg.values, d.target.values
print("n", len(d), "treated share", T.mean().round(3), "| conv T/C", Y[T==1].mean().round(4), Y[T==0].mean().round(4))
ate = Y[T==1].mean() - Y[T==0].mean(); se = np.sqrt(Y[T==1].var()/(T==1).sum() + Y[T==0].var()/(T==0).sum())
print("ATE", round(ate,4), "se", round(se,4), "balance (std diff):", {k: round(float((X[k][T==1].mean()-X[k][T==0].mean())/X[k].std()),3) for k in ["age","tenure","n_rec","spend","recency"]})

P = dict(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)
sc = {k: np.zeros(len(d)) for k in ["S-learner","T-learner","Class-transform","X-learner"]}
for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, T*2 + Y):
    Xt, Tt, Yt = X.iloc[tr], T[tr], Y[tr]
    s = lgb.LGBMClassifier(**P).fit(Xt.assign(t=Tt), Yt)
    sc["S-learner"][te] = s.predict_proba(X.iloc[te].assign(t=1))[:,1] - s.predict_proba(X.iloc[te].assign(t=0))[:,1]
    m1 = lgb.LGBMClassifier(**P).fit(Xt[Tt==1], Yt[Tt==1]); m0 = lgb.LGBMClassifier(**P).fit(Xt[Tt==0], Yt[Tt==0])
    p1, p0 = m1.predict_proba(X.iloc[te])[:,1], m0.predict_proba(X.iloc[te])[:,1]; sc["T-learner"][te] = p1 - p0
    z = (Tt == Yt).astype(int); ct = lgb.LGBMClassifier(**P).fit(Xt, z); sc["Class-transform"][te] = 2*ct.predict_proba(X.iloc[te])[:,1] - 1
    # X-learner: imputed effects
    p1tr, p0tr = m1.predict_proba(Xt)[:,1], m0.predict_proba(Xt)[:,1]
    D1 = Yt[Tt==1] - p0tr[Tt==1]; D0 = p1tr[Tt==0] - Yt[Tt==0]
    r1 = lgb.LGBMRegressor(**P).fit(Xt[Tt==1], D1); r0 = lgb.LGBMRegressor(**P).fit(Xt[Tt==0], D0)
    e = Tt.mean(); sc["X-learner"][te] = e*r0.predict(X.iloc[te]) + (1-e)*r1.predict(X.iloc[te])
rng = np.random.default_rng(0); sc["Random"] = rng.random(len(d))

def ig_at(score, phi):  # incremental conversions per client in top-phi share, scaled to full population
    k = int(phi*len(d)); o = np.argsort(-score)[:k]; t, y = T[o], Y[o]
    return (y[t==1].mean() - y[t==0].mean()) * phi
rows = []
B = 200
for name, s in sc.items():
    q = qini_auc_score(Y, s, T); a = uplift_auc_score(Y, s, T); u30 = uplift_at_k(Y, s, T, strategy="overall", k=0.3)
    bs = []
    for _ in range(B):
        ix = rng.integers(0, len(d), len(d)); bs.append(qini_auc_score(Y[ix], s[ix], T[ix]))
    rows.append(dict(model=name, qini_auc=q, qini_ci_lo=np.percentile(bs,2.5), qini_ci_hi=np.percentile(bs,97.5), auuc=a, uplift_at_30=u30,
                     IG_30=ig_at(s,.3), IG_50=ig_at(s,.5), IG_100=ig_at(s,1.0)))
res = pd.DataFrame(rows).round(4); res.to_csv("reports/results/h5_uplift.csv", index=False); print(res.to_string())

# profit: Pi(phi)=m*IG(phi)*N - c*phi*N ; per client, in units of m; ratio c/m varies
best = "T-learner" if res.set_index("model").qini_auc.drop("Random").idxmax() == "T-learner" else res.set_index("model").qini_auc.drop("Random").idxmax()
print("best by Qini:", best)
phis = np.linspace(0.02, 1, 50); out = []
for ratio in [0.005, 0.01, 0.02, 0.03]:
    mass = ig_at(sc["Random"], 1.0) - ratio
    pi = [(ig_at(sc[best], p) - ratio*p) for p in phis]; i = int(np.argmax(pi))
    out.append(dict(c_over_m=ratio, mass_profit_per_client=mass, best_model=best, opt_phi=phis[i], targeted_profit_per_client=pi[i], gain_vs_mass=pi[i]-mass))
# bootstrap CI of (targeted - mass) profit gain at the chosen phi (scores are out-of-fold; phi and model fixed ex ante from point estimates)
def ig_b(score, phi, ix):
    t_, y_, s_ = T[ix], Y[ix], score[ix]; k = int(phi*len(ix)); o = np.argsort(-s_)[:k]; tt, yy = t_[o], y_[o]
    return (yy[tt==1].mean() - yy[tt==0].mean()) * phi
for row in out:
    g_ = []
    for _ in range(300):
        ix = rng.integers(0, len(d), len(d)); ate_b = Y[ix][T[ix]==1].mean() - Y[ix][T[ix]==0].mean()
        g_.append((ig_b(sc[best], row["opt_phi"], ix) - row["c_over_m"]*row["opt_phi"]) - (ate_b - row["c_over_m"]))
    row["gain_ci_lo"], row["gain_ci_hi"] = np.percentile(g_, 2.5), np.percentile(g_, 97.5)
pd.DataFrame(out).round(5).to_csv("reports/results/h5_profit.csv", index=False); print(pd.DataFrame(out).round(5).to_string())

fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for name in ["T-learner","X-learner","S-learner","Class-transform","Random"]:
    x_, y_ = qini_curve(Y, sc[name], T); ax[0].plot(x_/len(d), y_, label=name, lw=1.4)
ax[0].set(xlabel="Доля охвата φ", ylabel="Qini (приростные конверсии)", title="Кривые Qini, X5 RetailHero"); ax[0].legend(fontsize=7)
for ratio in [0.005, 0.01, 0.02]:
    ax[1].plot(phis, [ig_at(sc[best], p) - ratio*p for p in phis], label=f"c/m = {ratio}")
ax[1].set(xlabel="Доля охвата φ", ylabel="Прибыль на клиента / m", title=f"Прибыль таргетинга ({best})"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig("reports/results/fig_h5_qini_profit.png", dpi=170)
