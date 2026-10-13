import numpy as np, pandas as pd, statsmodels.api as sm
from patsy import dmatrix

def design(df, spline_df, extra_cols=(), storm="storm", lags=0):
    """Controls: DOW FE, holiday, weather, natural spline trend. Returns X (with storm + lags) and control-only matrix."""
    t = np.arange(len(df))
    trend = dmatrix(f"cr(t, df={spline_df}) - 1", {"t": t}, return_type="dataframe").values[:, 1:]  # drop one column: spline basis spans the constant
    dow = pd.get_dummies(df.index.dayofweek, prefix="dow", drop_first=True).astype(float).values
    ctrl = np.column_stack([dow, df.holiday.values, trend] + [df[c].values for c in extra_cols])
    S = np.column_stack([df[storm].shift(j).fillna(0).values for j in range(lags + 1)])
    return S, ctrl

def fit(y, S, ctrl, maxlags=7):
    X = sm.add_constant(np.column_stack([S, ctrl]))
    return sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})

def perm_p(y, df, spline_df, extra, lags, B=2000, seed=0, storm="storm"):
    """Block permutation (within month-year) of the storm series; statistic = cumulative beta."""
    rng = np.random.default_rng(seed)
    S, ctrl = design(df, spline_df, extra, storm, lags)
    obs = fit(y, S, ctrl).params[1:2 + lags].sum()
    grp = df.index.to_period("M"); idx = {g: np.where(grp == g)[0] for g in grp.unique()}
    tmp = df.copy(); out = []
    for _ in range(B):
        s = tmp[storm].values.copy()
        for ix in idx.values(): s[ix] = rng.permutation(s[ix])
        tmp[storm] = s
        S2, _ = design(tmp, spline_df, extra, storm, lags)
        X = sm.add_constant(np.column_stack([S2, ctrl]))
        b = np.linalg.lstsq(X, y, rcond=None)[0][1:2 + lags].sum(); out.append(b)
    out = np.array(out)
    return obs, (np.abs(out) >= abs(obs)).mean()
