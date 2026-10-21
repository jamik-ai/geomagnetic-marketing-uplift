"""H5 replication on two further Russian randomized experiments: Lenta (retail, 687k) and MegaFon (telecom, 600k)."""
import sys, numpy as np, pandas as pd, lightgbm as lgb, warnings; warnings.filterwarnings("ignore")
from sklearn.model_selection import StratifiedKFold
from sklift.metrics import qini_auc_score, uplift_at_k
name = sys.argv[1]
if name == "lenta":
    d = pd.read_csv("data/raw/lenta_dataset.csv.gz"); T = (d.group == "test").astype(int).values; Y = d.response_att.values
    X = d.drop(columns=["group", "response_att"]); 
    for c in X.select_dtypes("object").columns: X[c] = X[c].astype("category")
else:
    d = pd.read_csv("data/raw/megafon_dataset.csv.gz"); T = (d.treatment_group == "treatment").astype(int).values; Y = d.conversion.values; X = d.drop(columns=["treatment_group", "conversion"])
n = len(d); ate = Y[T==1].mean() - Y[T==0].mean(); se = np.sqrt(Y[T==1].var()/(T==1).sum() + Y[T==0].var()/(T==0).sum())
print(name, "n", n, "treated", T.mean().round(3), "conv T/C", Y[T==1].mean().round(4), Y[T==0].mean().round(4), "ATE", round(ate,4), "se", round(se,4), flush=True)
P = dict(n_estimators=150, learning_rate=0.06, num_leaves=31, min_child_samples=300, subsample=0.7, subsample_freq=1, colsample_bytree=0.7, verbose=-1, random_state=0, n_jobs=8)
sc = {k: np.zeros(n) for k in ["S-learner", "T-learner", "Class-transform", "X-learner"]}
for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, T*2 + Y):
    Xt, Tt, Yt, Xe = X.iloc[tr], T[tr], Y[tr], X.iloc[te]
    s = lgb.LGBMClassifier(**P).fit(Xt.assign(t=Tt), Yt); sc["S-learner"][te] = s.predict_proba(Xe.assign(t=1))[:,1] - s.predict_proba(Xe.assign(t=0))[:,1]
    m1 = lgb.LGBMClassifier(**P).fit(Xt[Tt==1], Yt[Tt==1]); m0 = lgb.LGBMClassifier(**P).fit(Xt[Tt==0], Yt[Tt==0])
    sc["T-learner"][te] = m1.predict_proba(Xe)[:,1] - m0.predict_proba(Xe)[:,1]
    sc["Class-transform"][te] = 2*lgb.LGBMClassifier(**P).fit(Xt, (Tt == Yt).astype(int)).predict_proba(Xe)[:,1] - 1
    p1, p0 = m1.predict_proba(Xt)[:,1], m0.predict_proba(Xt)[:,1]
    r1 = lgb.LGBMRegressor(**P).fit(Xt[Tt==1], Yt[Tt==1] - p0[Tt==1]); r0 = lgb.LGBMRegressor(**P).fit(Xt[Tt==0], p1[Tt==0] - Yt[Tt==0])
    e = Tt.mean(); sc["X-learner"][te] = e*r0.predict(Xe) + (1-e)*r1.predict(Xe)
    print("fold done", flush=True)
rng = np.random.default_rng(0); sc["Random"] = rng.random(n)
def ig(score, phi, ix=None):
    ix = np.arange(n) if ix is None else ix; s_, t_, y_ = score[ix], T[ix], Y[ix]; o = np.argsort(-s_)[:int(phi*len(ix))]; tt, yy = t_[o], y_[o]
    return (yy[tt==1].mean() - yy[tt==0].mean()) * phi
rows = []
for k, s in sc.items():
    bs = []
    for _ in range(100):
        ix = rng.integers(0, n, n); bs.append(qini_auc_score(Y[ix], s[ix], T[ix]))
    rows.append(dict(dataset=name, model=k, qini_auc=qini_auc_score(Y, s, T), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), uplift_30=uplift_at_k(Y, s, T, strategy="overall", k=0.3), IG_30=ig(s, .3), IG_50=ig(s, .5), IG_100=ig(s, 1.0)))
res = pd.DataFrame(rows).round(4); res.to_csv(f"reports/results/h5_{name}.csv", index=False); print(res.to_string())
best = res[res.model != "Random"].sort_values("qini_auc").iloc[-1].model; phis = np.linspace(.02, 1, 50); out = []
for ratio_mult in (0.25, 0.5, 1.0):               # c/m as a share of the average treatment effect
    ratio = ratio_mult * ate
    pi = [ig(sc[best], p) - ratio*p for p in phis]; i = int(np.argmax(pi)); mass = ate - ratio
    g = []
    for _ in range(100):
        ix = rng.integers(0, n, n); a_b = Y[ix][T[ix]==1].mean() - Y[ix][T[ix]==0].mean(); g.append((ig(sc[best], phis[i], ix) - ratio*phis[i]) - (a_b - ratio))
    out.append(dict(dataset=name, best=best, c_over_ate=ratio_mult, c_over_m=ratio, opt_phi=phis[i], mass=mass, targeted=pi[i], gain=pi[i]-mass, lo=np.percentile(g, 2.5), hi=np.percentile(g, 97.5)))
pd.DataFrame(out).round(5).to_csv(f"reports/results/h5_{name}_profit.csv", index=False); print(pd.DataFrame(out).round(5).to_string())
