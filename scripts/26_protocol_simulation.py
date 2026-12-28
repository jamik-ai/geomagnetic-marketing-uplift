"""How often does each uplift protocol report a gain that does not exist?

Real X5 customers of the control group (features and purchases, nobody was mailed) get a random
placebo mailing, so the true gain of targeting is zero by construction. Scenarios:

* ``placebo``: random mailing only;
* ``leak``: one extra feature, a flag "responded to campaigns", which is updated after the mailing
  for a share ``strength`` of the mailed buyers, so it depends on the arm and on the purchase.
  The effect is still zero;
* ``assignment``: the same flag is updated for a share ``strength`` of all mailed customers, so it
  depends on the arm only. The effect is still zero;
* ``effect``: no leak, but the mailing works better for infrequent buyers, with the average
  effect ``strength``. Shows how often each protocol finds a real gain.

Every replicate draws ``n`` customers and applies the four ways of inference of
``geomag.protocol`` with and without the assignment audit, i.e. an ablation of the protocol.

Replicates are saved to data/interim/protocol_simulation/<hash of the code>/, so an interrupted run
resumes and a change of the method starts from scratch.

Usage: python scripts/26_protocol_simulation.py [--reps 500] [--jobs 2]
Result: reports/results/protocol_simulation.csv
"""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from geomag import protocol
from geomag.datasets import x5_uplift_data
from geomag.io import save_table
from geomag.paths import get_paths
from geomag.protocol import audit_features, claims
from geomag.uplift import class_transform_target

FOLDS, BASE_FLAG = 3, 0.3
SMALL, LARGE = 20_000, 60_000
CHUNK = 50
PARAMS = {
    "n_estimators": 60,
    "learning_rate": 0.06,
    "num_leaves": 15,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "verbose": -1,
    "n_jobs": 1,
}
SCENARIOS = [  # scenario, strength, customers
    ("placebo", 0.0, SMALL),
    ("leak", 0.02, SMALL),
    ("leak", 0.05, SMALL),
    ("leak", 0.1, SMALL),
    ("leak", 0.2, SMALL),
    ("effect", 0.03, SMALL),
    ("effect", 0.06, SMALL),
    ("placebo", 0.0, LARGE),
    ("leak", 0.05, LARGE),
    ("effect", 0.03, LARGE),
    ("assignment", 0.06, SMALL),  # shifts the flag as much as the leak of 0.1
    ("assignment", 0.2, SMALL),
]
POOL: tuple[pd.DataFrame, np.ndarray] | None = None


def fast_scores(x: pd.DataFrame, t: np.ndarray, y: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    """Out-of-fold scores of the T-learner and the class transformation (small models)."""
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedKFold

    params = {**PARAMS, "random_state": seed}
    out = {"T-learner": np.zeros(len(y)), "Class-transform": np.zeros(len(y))}
    for tr, te in StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(x, t * 2 + y):
        xt, tt, yt, xe = x.iloc[tr], t[tr], y[tr], x.iloc[te]
        fits = [
            lgb.LGBMClassifier(**params).fit(xt[tt == a], yt[tt == a]).predict_proba(xe)[:, 1]
            for a in (1, 0)
        ]
        out["T-learner"][te] = fits[0] - fits[1]
        z, w = class_transform_target(tt, yt)
        model = lgb.LGBMClassifier(**params).fit(xt, z, sample_weight=w)
        out["Class-transform"][te] = model.predict_proba(xe)[:, 1]
    return out


def draw(
    scenario: str, strength: float, n: int, rep: int
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Features, placebo mailing and purchases of one simulated experiment."""
    x_all, y_all = POOL
    rng = np.random.default_rng([rep, SCENARIOS.index((scenario, strength, n))])
    ix = rng.choice(len(y_all), n, replace=False)
    x, y = x_all.iloc[ix].reset_index(drop=True), y_all[ix].copy()
    t = rng.integers(0, 2, n)
    flag = (rng.random(n) < BASE_FLAG).astype(int)
    if scenario == "effect":
        # the least frequent 30 % of buyers get twice the average effect, the others the rest
        rare = (x.n_rec.rank(pct=True) <= 0.3).to_numpy()
        tau = np.where(rare, 2 * strength, strength * (1 - 0.6) / 0.7)
        p_convert = np.zeros(n)
        for group in (rare, ~rare):
            p_convert[group] = tau[group] / (1 - y[group].mean())
        y = np.where((t == 1) & (y == 0) & (rng.random(n) < p_convert), 1, y)
    if scenario == "leak":
        flag = np.maximum(flag, t * y * (rng.random(n) < strength))
    if scenario == "assignment":
        flag = np.maximum(flag, t * (rng.random(n) < strength))
    x["campaign_flag"] = flag
    return x, t, y


def replicate(task: tuple[str, float, int, int]) -> pd.DataFrame:
    scenario, strength, n, rep = task
    x, t, y = draw(scenario, strength, n, rep)
    dropped = audit_features(x, t, missing=False)  # the simulated leak is in the values
    raw = claims(fast_scores(x, t, y, rep), t, y, seed=rep).assign(audit=False)
    if dropped:
        clean = fast_scores(x.drop(columns=dropped), t, y, rep)
        audited = claims(clean, t, y, seed=rep).assign(audit=True)
    else:
        audited = raw.assign(audit=True)
    return pd.concat([raw, audited]).assign(
        scenario=scenario,
        strength=strength,
        n=n,
        rep=rep,
        flagged="campaign_flag" in dropped,
        n_dropped=len(dropped),
    )


def init(pool_file: str) -> None:
    global POOL
    d = pd.read_parquet(pool_file)
    POOL = d.drop(columns="y"), d.y.to_numpy()


def summarise(d: pd.DataFrame) -> pd.DataFrame:
    keys = ["scenario", "strength", "n", "audit", "inference"]
    out = d.groupby(keys, sort=False).agg(
        replications=("rep", "size"),
        claim_rate=("claimed", "mean"),
        gain_mean=("gain", "mean"),
        flag_caught=("flagged", "mean"),
    )
    out["claim_rate_se"] = np.sqrt(out.claim_rate * (1 - out.claim_rate) / out.replications)
    return out.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=500)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    x, t, y = x5_uplift_data()
    pool_file: Path = get_paths().interim / "x5_control_pool.parquet"
    x[t == 0].assign(y=y[t == 0]).to_parquet(pool_file)
    del x, t, y
    code = Path(__file__).read_bytes() + Path(protocol.__file__).read_bytes()
    folder = get_paths().interim / "protocol_simulation" / hashlib.sha256(code).hexdigest()[:10]
    folder.mkdir(parents=True, exist_ok=True)
    parts = []
    with ProcessPoolExecutor(args.jobs, initializer=init, initargs=(str(pool_file),)) as pool:
        for start in range(0, args.reps, CHUNK):
            for k, (scenario, strength, n) in enumerate(SCENARIOS):
                stop = min(start + CHUNK, args.reps)
                saved = folder / f"scenario{k}_rep{start}-{stop}.parquet"
                if not saved.exists():
                    tasks = [(scenario, strength, n, rep) for rep in range(start, stop)]
                    pd.concat(pool.map(replicate, tasks)).to_parquet(saved)
                parts.append(pd.read_parquet(saved))
            print(f"{stop}/{args.reps} replicates of every scenario", flush=True)
    table = summarise(pd.concat(parts))
    save_table(table, "protocol_simulation", decimals=4)
    print(table.to_string())


if __name__ == "__main__":
    main()
