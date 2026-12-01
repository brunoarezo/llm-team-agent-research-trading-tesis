import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mom_bars": (10, 120, "int"),
    "vol_bars": (10, 90, "int"),
    "vol_q": (0.2, 0.8, "float"),
    "vol_rank_bars": (150, 1200, "int"),
}


def indicators(df, mom_bars, vol_bars, vol_q, vol_rank_bars):
    close = df["close"]

    momentum = close - close.shift(mom_bars)

    returns = close.pct_change()
    realized_vol = returns.rolling(vol_bars).std()

    vol_threshold = realized_vol.rolling(vol_rank_bars).quantile(vol_q)

    out = pd.DataFrame(index=df.index)
    out["momentum"] = momentum
    out["realized_vol"] = realized_vol
    out["vol_threshold"] = vol_threshold
    out["vol_compressed"] = (realized_vol < vol_threshold).astype(float)
    return out


def generate_signals(df, mom_bars, vol_bars, vol_q, vol_rank_bars):
    ind = indicators(df, mom_bars, vol_bars, vol_q, vol_rank_bars)

    momentum_positive = ind["momentum"] > 0
    vol_compressed = ind["realized_vol"] < ind["vol_threshold"]

    valid = ind["momentum"].notna() & ind["realized_vol"].notna() & ind["vol_threshold"].notna()

    entries = momentum_positive & vol_compressed & valid

    momentum_fades = ind["momentum"] <= 0
    vol_expands = ind["realized_vol"] >= ind["vol_threshold"]
    exits = (momentum_fades | vol_expands) & valid

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits