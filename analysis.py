import numpy as np
import pandas as pd

def load(path="prices.csv"):
    d = pd.read_csv(path, parse_dates=["date"])
    d["price"] = pd.to_numeric(d["price"])
    # Keep foods observed in at least 30 months (drops sparse series)
    months = d.groupby("commodity")["date"].nunique()
    return d[d.commodity.isin(months[months >= 30].index)]

def monthly_changes(d):
    """Median % change per food, comparing each market only with itself
    in the previous month, so a changing set of markets does not look
    like a price change."""
    wide = d.pivot_table(index="date", columns=["commodity", "market"], values="price")
    wide = wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="MS") + pd.Timedelta(days=14))
    change = wide.pct_change(fill_method=None) * 100
    return change.T.groupby(level="commodity").median().T

def pca(changes):
    x = changes.dropna(how="all").dropna()
    z = (x - x.mean()) / x.std()
    U, s, Vt = np.linalg.svd(z.values, full_matrices=False)
    share = s**2 / np.sum(s**2) * 100
    loadings = pd.DataFrame(Vt.T, index=x.columns, columns=[f"PC{i+1}" for i in range(len(s))])
    error = np.sqrt(np.clip(100 - np.cumsum(share), 0, None) / 100) * 100
    return share, loadings, error, len(x)
