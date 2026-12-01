import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (12, 20, "int"),
    "dd_max": (0.47, 0.77, "float"),
}


def indicators(df, n, dd_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr20 = tr.rolling(window=20, min_periods=20).mean().shift(1)

    techo = close.rolling(window=n, min_periods=n).max().shift(1)

    def rolling_dd(window_vals, atr_val):
        if np.isnan(atr_val) or atr_val == 0:
            return np.nan
        running_max = -np.inf
        max_dd = -np.inf
        for v in window_vals:
            if v > running_max:
                running_max = v
            dd_i = (running_max - v) / atr_val
            if dd_i > max_dd:
                max_dd = dd_i
        return max_dd

    n_int = int(n)
    dd_raw = pd.Series(index=df.index, dtype=float)
    closes_vals = close.values
    atr_vals = atr20.values

    for i in range(len(df)):
        if i < n_int:
            dd_raw.iloc[i] = np.nan
            continue
        window_vals = closes_vals[i - n_int:i + 1]
        atr_val = atr_vals[i]
        dd_raw.iloc[i] = rolling_dd(window_vals, atr_val)

    dd_norm = dd_raw / math.sqrt(n_int / 8.0)

    out = pd.DataFrame(index=df.index)
    out["atr20"] = atr20
    out["techo"] = techo
    out["dd_raw"] = dd_raw
    out["dd_norm"] = dd_norm
    out["umbral_magnitud"] = techo + 0.5 * atr20
    return out


def generate_signals(df, n, dd_max):
    close = df["close"]
    ind = indicators(df, n, dd_max)

    cond_magnitud = close > ind["umbral_magnitud"]
    cond_textura = ind["dd_norm"] <= dd_max

    entries_raw = cond_magnitud & cond_textura
    entries_raw = entries_raw.fillna(False)

    n_int = int(n)
    hold = 12
    stop_scale = 2.0

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    close_vals = close.values
    atr_vals = ind["atr20"].values
    n_bars = len(df)

    for i in range(n_bars):
        if not in_position:
            if i >= n_int and entries_raw.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
        else:
            bars_held = i - entry_idx
            exit_signal = False

            if bars_held >= hold:
                exit_signal = True

            if not np.isnan(entry_atr) and close_vals[i] <= entry_price - stop_scale * entry_atr:
                exit_signal = True

            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan

    return entries, exits