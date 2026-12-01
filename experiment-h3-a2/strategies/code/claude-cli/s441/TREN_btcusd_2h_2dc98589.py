import pandas as pd
import numpy as np

PARAM_SPACE = {
    "breakout_window": (20, 140, "int"),
    "atr_window": (10, 70, "int"),
    "vol_cap_q": (0.4, 0.95, "float"),
    "atr_mult": (1.5, 5.5, "float"),
}


def _atr(df, atr_window):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_window, min_periods=atr_window).mean()
    return atr


def indicators(df, breakout_window, atr_window, vol_cap_q, atr_mult):
    atr = _atr(df, atr_window)
    atr_rel = atr / df["close"]

    atr_rel_quantile = atr_rel.rolling(window=500, min_periods=atr_window).quantile(vol_cap_q)

    prior_high = df["high"].shift(1).rolling(window=breakout_window, min_periods=breakout_window).max()

    vol_median = df["volume"].rolling(window=atr_window, min_periods=atr_window).median()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_rel"] = atr_rel
    out["atr_rel_quantile"] = atr_rel_quantile
    out["prior_high"] = prior_high
    out["vol_median"] = vol_median
    return out


def generate_signals(df, breakout_window, atr_window, vol_cap_q, atr_mult):
    ind = indicators(df, breakout_window, atr_window, vol_cap_q, atr_mult)

    breakout = df["close"] > ind["prior_high"]
    vol_below_cap = ind["atr_rel"] < ind["atr_rel_quantile"]
    volume_ok = df["volume"] > ind["vol_median"]

    entries = breakout & vol_below_cap & volume_ok
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    max_close = -np.inf
    close = df["close"].values
    atr_vals = ind["atr"].values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                max_close = close[i]
        else:
            if close[i] > max_close:
                max_close = close[i]
            atr_i = atr_vals[i]
            if not np.isnan(atr_i):
                threshold = max_close - atr_mult * atr_i
                if close[i] < threshold:
                    exits_vals[i] = True
                    in_position = False
                    max_close = -np.inf

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits