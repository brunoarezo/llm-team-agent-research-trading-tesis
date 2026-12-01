import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "k_entry": (1.0, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "stop_atr": (1.0, 4.0, "float"),
}

MAX_BARS = 24


def indicators(df, ma_n, k_entry, atr_n, vol_mult, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    std = close.rolling(ma_n, min_periods=ma_n).std(ddof=0)
    lower_band = ma - k_entry * std

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["std"] = std
    out["lower_band"] = lower_band
    out["true_range"] = tr
    out["atr"] = atr
    out["capitulation_ratio"] = tr / atr
    return out


def generate_signals(df, ma_n, k_entry, atr_n, vol_mult, stop_atr):
    ind = indicators(df, ma_n, k_entry, atr_n, vol_mult, stop_atr)
    close = df["close"]

    cond = (close < ind["lower_band"]) & (ind["true_range"] > vol_mult * ind["atr"])
    cond = cond.fillna(False)

    prev_cond = cond.shift(1).fillna(False)
    entries = cond & (~prev_cond)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    close_vals = close.values
    ma_vals = ind["ma"].values
    atr_vals = ind["atr"].values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            c = close_vals[i]
            hit_target = (not np.isnan(ma_vals[i])) and c > ma_vals[i]
            hit_stop = (not np.isnan(entry_atr)) and c < (entry_price - stop_atr * entry_atr)
            hit_time = bars_in_trade >= MAX_BARS
            if hit_target or hit_stop or hit_time:
                exits_vals[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_price = close_vals[i]
            entry_atr = atr_vals[i]
            bars_in_trade = 0

    exits = pd.Series(exits_vals, index=df.index)
    return entries, exits