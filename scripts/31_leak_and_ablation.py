"""H3 and the ablation: what a leak of the assignment does and what each part of the protocol adds.

Leak experiment (E1-E8), real mailings with controlled feature sets:

* E1 published features; E2, E3 without one suspicious feature; E4 without both;
* E5, E6: E4 plus an artificial flag weakly or strongly related to the assignment;
* E7: suspicious features permuted over all customers; E8: permuted inside the arms, so only their
  link with the assignment is left.

X5 has one source of leak (first redemptions after the mailing), hence no E2, E3 and E8.

Ablation (B0-B6), the same trained models and test customers in every row:

* B0 random customers; B1 best customers by the RFM score, B1u RFM segments ranked by their effect
  in the training part; B2 response model, i.e. the usual purchase classifier;
* B3 uplift model on the published features, learner chosen on the customers it is evaluated on;
* B4: B3 + assignment audit; B5: B4 + coverage chosen for the contact cost;
* B6: B5 with the learner and the coverage chosen on separate validation customers.

B0-B4 mail 30 % of the customers. Gains are over the better of mailing everyone and no one, in
units of the average effect. ``seconds`` is the training time of the models a row needs.

Results: reports/results/leak_experiment.csv, nested_ablation.csv
"""

from __future__ import annotations

import argparse
from importlib import import_module

import numpy as np
import pandas as pd
from sklift.metrics import uplift_auc_score

from geomag.config import load_config
from geomag.datasets import FEATURE_SETS, leak_experiment
from geomag.evaluate import COSTS
from geomag.io import save_table
from geomag.nested import NestedEvaluation, Strategy, grid_position
from geomag.uplift import LEARNERS, assignment_auc, lgbm_params

nested_folds = import_module("29_nested_scores").nested_folds
AT30 = grid_position(0.3)
CODES = {
    "all": "E1",
    "no_sms": "E2",
    "no_viber": "E3",
    "clean": "E4",
    "weak": "E5",
    "strong": "E6",
    "shuffled": "E7",
    "shuffled_within": "E8",
}
SHOWN_COSTS = (0.5, 0.8, 1.0, 1.25)


def metrics(ev: NestedEvaluation, strategy: Strategy, result: dict) -> dict:
    """The common set of metrics of one row."""
    boot, point = result["boot"], result["point"]
    auuc = [
        uplift_auc_score(ev.y[f["test"]], f[f"test/{m}"], ev.t[f["test"]])
        for f, m in zip(ev.folds, strategy.methods, strict=True)
    ]
    if boot is None:  # a mean over random orders has no interval of its own
        boot = {k: np.full((1, *np.shape(v)), np.nan) for k, v in point.items()}
    row = {
        "learners": "/".join(dict.fromkeys(strategy.methods)),
        "qini": point["qini"],
        "qini_lo": np.quantile(boot["qini"], 0.025),
        "qini_hi": np.quantile(boot["qini"], 0.975),
        "auuc": np.mean(auuc),
        "ig_30_pp": 100 * point["share"][AT30] * point["ate"],
        "share_at_30": point["share"][AT30],
        "share_lo": np.quantile(boot["share"][:, AT30], 0.025),
        "share_hi": np.quantile(boot["share"][:, AT30], 0.975),
    }
    for c in SHOWN_COSTS:
        j = int(np.argmin(np.abs(COSTS - c)))
        row |= {
            f"gain_{c}": point["gain"][j],
            f"gain_{c}_lo": np.quantile(boot["gain"][:, j], 0.025),
            f"gain_{c}_hi": np.quantile(boot["gain"][:, j], 0.975),
        }
    return row


def seconds(ev: NestedEvaluation, methods: tuple[str, ...]) -> float:
    return float(np.mean([sum(f[f"seconds/{m}"] for m in methods) for f in ev.folds]))


def leak_rows(name: str, features: str, cfg: dict, n_boot: int) -> list[dict]:
    up = cfg["uplift"]
    folds, t, y = nested_folds(name, features)
    ev = NestedEvaluation(folds, t, y)
    strategies = {"usual": ev.same_data_strategy(), "independent": ev.strategy()}
    out = ev.run(strategies, n_boot, up["seed"])
    x, _, _ = leak_experiment(name, features)
    auc = assignment_auc(x, t, lgbm_params(up[name]["learning"], up["seed"]), up["seed"])
    return [
        {
            "dataset": name,
            "experiment": CODES[features],
            "features": features,
            "n_features": x.shape[1],
            "assignment_auc": auc,
            "protocol": protocol,
            **metrics(ev, strategies[protocol], out[protocol]),
        }
        for protocol in strategies
    ]


def random_row(ev: NestedEvaluation, draws: int = 50) -> dict:
    """B0: expectation of random targeting, the mean over many random orders of the customers."""
    rng = np.random.default_rng(50)
    rows = []
    for _ in range(draws):
        folds = [f | {"test/random": rng.random(len(f["test"]))} for f in ev.folds]
        shuffled = NestedEvaluation.__new__(NestedEvaluation)
        shuffled.folds, shuffled.t, shuffled.y = folds, ev.t, ev.y
        strategy = ev.strategy("random", 0.3)
        point = shuffled.run({"B0": strategy}, 0)["B0"]["point"]
        rows.append(metrics(shuffled, strategy, {"point": point, "boot": None}))
    return pd.DataFrame(rows).mean(numeric_only=True).to_dict() | {"learners": "random"}


def ablation_rows(name: str, cfg: dict, n_boot: int) -> list[dict]:
    def rows(features: str, build) -> list[dict]:
        folds, t, y = nested_folds(name, features)
        ev = NestedEvaluation(folds, t, y)
        plan = build(ev)
        out = ev.run({k: s for k, (s, _) in plan.items()}, n_boot, cfg["uplift"]["seed"])
        dropped = np.mean([f["dropped"] for f in folds])
        base = {"dataset": name, "variant": "B0", "features": features, "dropped_mean": 0.0}
        first = [base | random_row(ev) | {"seconds": 0.0}] if features == "clean" else []
        return first + [
            {
                "dataset": name,
                "variant": k,
                "features": features,
                "dropped_mean": dropped,
                **metrics(ev, s, out[k]),
                "seconds": seconds(ev, trained),
            }
            for k, (s, trained) in plan.items()
        ]

    return [
        *rows(
            "clean",
            lambda ev: {
                "B1": (ev.strategy("rfm_score", 0.3), ("rfm_score",)),
                "B1u": (ev.strategy("rfm_uplift", 0.3), ("rfm_uplift",)),
                "B2": (ev.strategy("response", 0.3), ("response",)),
            },
        ),
        *rows("all", lambda ev: {"B3": (ev.same_data_strategy(0.3), LEARNERS)}),
        *rows(
            "audited",
            lambda ev: {
                "B4": (ev.same_data_strategy(0.3), LEARNERS),
                "B5": (ev.same_data_strategy(), LEARNERS),
                "B6": (ev.strategy(), LEARNERS),
            },
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(FEATURE_SETS), help="print one dataset only")
    parser.add_argument("--boot", type=int, default=2000)
    args = parser.parse_args()
    cfg = load_config()
    names = [args.dataset] if args.dataset else list(FEATURE_SETS)
    ablation = pd.DataFrame([r for n in names for r in ablation_rows(n, cfg, args.boot)])
    leak = pd.DataFrame(
        [
            r
            for n in names
            for f in FEATURE_SETS[n]
            if f != "audited"
            for r in leak_rows(n, f, cfg, args.boot)
        ]
    )
    if not args.dataset:
        save_table(ablation, "nested_ablation", decimals=5)
        save_table(leak, "leak_experiment", decimals=5)
    hidden = [c for c in leak if c.endswith(("_lo", "_hi")) and c.startswith("gain")]
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(ablation.drop(columns=hidden).round(4).to_string())
        print(leak.drop(columns=hidden).round(4).to_string())


if __name__ == "__main__":
    main()
