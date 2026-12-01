import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ch": (10, 100, "int"),
    "n_vol": (5, 40, "int"),
    "n_ref": (60, 500, "int"),
    "vol_pct": (30.0, 80.0, "float"),
    "n_exit": (5, 60, "int"),
}


def indicators(df, n_ch, n_vol, n_ref, vol_pct, n_exit):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high = high.shift(1).rolling(n_ch).max()
    donchian_low_exit = low.shift(1).rolling(n_exit).min()

    ret = close.pct_change()
    realized_vol = ret.rolling(n_vol).std()

    vol_percentile = realized_vol.rolling(n_ref).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    vol_threshold = realized_vol.rolling(n_ref).quantile(vol_pct / 100.0)

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["realized_vol"] = realized_vol
    out["vol_percentile"] = vol_percentile
    out["vol_threshold"] = vol_threshold

    return out


def generate_signals(df, n_ch, n_vol, n_ref, vol_pct, n_exit):
    ind = indicators(df, n_ch, n_vol, n_ref, vol_pct, n_exit)
    close = df["close"]

    breakout = close > ind["donchian_high"]
    contained_vol = ind["realized_vol"] < ind["vol_threshold"]

    entries = (breakout & contained_vol).fillna(False)
    exits = (close < ind["donchian_low_exit"]).fillna(False)

    return entries, exits