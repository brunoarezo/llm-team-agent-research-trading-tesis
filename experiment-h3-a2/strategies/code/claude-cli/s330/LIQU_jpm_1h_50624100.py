import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (8, 40, "int"),
    "n_look": (5, 30, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "vol_mult": (0.8, 2.0, "float"),
    "hold_max": (2, 5, "int"),
}


def indicators(df, n_atr, n_look, k_atr, vol_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    rolling_high = high.rolling(window=n_look, min_periods=n_look).max()
    threshold = rolling_high - k_atr * atr

    vol_avg = volume.rolling(window=n_atr, min_periods=n_atr).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["rolling_high"] = rolling_high
    out["entry_threshold"] = threshold
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = volume / vol_avg
    out["close_vs_threshold"] = close - threshold
    return out


def generate_signals(df, n_atr, n_look, k_atr, vol_mult, hold_max):
    close = df["close"]
    volume = df["volume"]

    ind = indicators(df, n_atr, n_look, k_atr, vol_mult, hold_max)
    atr = ind["atr"]
    threshold = ind["entry_threshold"]
    vol_avg = ind["vol_avg"]

    valid = atr.notna() & threshold.notna() & vol_avg.notna()

    raw_entry = (close <= threshold) & (volume > vol_mult * vol_avg) & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    close_vals = close.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr.iloc[i]
                bars_held = 0
        else:
            bars_held += 1
            target = entry_price + 0.5 * k_atr * entry_atr
            if close_vals[i] >= target:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0
            elif bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0

    return entries, exits