"""X5: line-level purchases -> receipt-level parquet + daily aggregates."""
import pandas as pd, numpy as np
cols = ["client_id","transaction_id","transaction_datetime","purchase_sum","store_id","product_id","product_quantity","trn_sum_from_iss"]
parts = []
for ch in pd.read_csv("data/raw/x5_purchases.csv.gz", usecols=cols, chunksize=4_000_000):
    g = ch.groupby("transaction_id", sort=False).agg(
        client_id=("client_id","first"), dt=("transaction_datetime","first"), total=("purchase_sum","first"),
        store=("store_id","first"), n_lines=("product_id","size"), n_items=("product_quantity","sum"))
    parts.append(g.reset_index())
r = pd.concat(parts)
r = r.groupby("transaction_id", as_index=False).agg(client_id=("client_id","first"), dt=("dt","first"),
        total=("total","first"), store=("store","first"), n_lines=("n_lines","sum"), n_items=("n_items","sum"))
r["dt"] = pd.to_datetime(r.dt); r["date"] = r.dt.dt.normalize()
r.to_parquet("data/raw/x5_receipts.parquet")
d = r.groupby("date").agg(receipts=("transaction_id","size"), clients=("client_id","nunique"),
        revenue=("total","sum"), mean_check=("total","mean"), median_check=("total","median"),
        mean_items=("n_items","mean"), stores=("store","nunique"))
d.to_csv("data/processed/x5_daily.csv")
print(len(r), r.client_id.nunique(), r.date.min(), r.date.max()); print(d.describe().round(1).T[["mean","min","max"]])
