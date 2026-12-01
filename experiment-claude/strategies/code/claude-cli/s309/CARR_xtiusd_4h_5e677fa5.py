import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (50, 300, "int"),
    "persist_bars": (1, 15, "int"),
    "vol_window": (5, 30, "int"),
    "vol_cap": (0.8, 1.5, "float"),
    "vol_cap_exit": (1.0, 2.5, "float"),
}


def indicators(df, ma_long, persist_bars, vol_window, vol_cap, vol_cap_exit):
    close = df["close"]

    sma_long = close.rolling(ma_long).mean()

    above_ma = close > sma_long
    persist_count = above_ma.astype(int).groupby(
        (~above_ma).cumsum()
    ).cumsum()

    returns = close.pct_change()
    realized_vol = returns.rolling(vol_window).std()

    vol_median = realized_vol.rolling(250, min_periods=50).median()

    vol_ratio = realized_vol / vol_median

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma_long
    out["above_ma"] = above_ma
    out["persist_count"] = persist_count
    out["realized_vol"] = realized_vol
    out["vol_median_250"] = vol_median
    out["vol_ratio"] = vol_ratio
    out["vol_cap_level"] = vol_median * vol_cap
    out["vol_cap_exit_level"] = vol_median * vol_cap_exit

    return out


def generate_signals(df, ma_long, persist_bars, vol_window, vol_cap, vol_cap_exit):
    ind = indicators(df, ma_long, persist_bars, vol_window, vol_cap, vol_cap_exit)

    close = df["close"]

    persistent_above = ind["persist_count"] >= persist_bars
    vol_contained = ind["realized_vol"] < ind["vol_cap_level"]

    entries = persistent_above & vol_contained

    below_ma = close < ind["sma_long"]
    vol_expanded = ind["realized_vol"] > ind["vol_cap_exit_level"]

    exits = below_ma | vol_expanded

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits