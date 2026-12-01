import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (20, 60, "int"),
    "n_salida": (3, 12, "int"),
    "hold_max": (10, 40, "int"),
    "atr_pct": (50.0, 90.0, "float"),
}


def indicators(df, n_canal, n_salida, hold_max, atr_pct):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    close_desc = (
        (close < close.shift(1))
        & (close.shift(1) < close.shift(2))
        & (close.shift(2) < close.shift(3))
    )

    canal_min = low.rolling(n_canal).min().shift(1)

    prev_high_max = high.shift(1).rolling(n_salida).max()

    prev_close = close.shift(1)
    high_low = high - low
    high_close = (high - prev_close).abs()
    low_close = (low - prev_close).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr10 = true_range.rolling(10).mean()

    atr_threshold = atr10.rolling(120).quantile(atr_pct / 100.0).shift(1)

    out = pd.DataFrame(index=df.index)
    out["close_desc"] = close_desc
    out["canal_min"] = canal_min
    out["prev_high_max"] = prev_high_max
    out["atr10"] = atr10
    out["atr_threshold"] = atr_threshold
    out["true_range"] = true_range

    return out


def generate_signals(df, n_canal, n_salida, hold_max, atr_pct):
    ind = indicators(df, n_canal, n_salida, hold_max, atr_pct)
    close = df["close"]
    low = df["low"]

    cond_desc = ind["close_desc"]
    cond_no_break = low > ind["canal_min"]
    cond_vol = ind["atr10"] < ind["atr_threshold"]

    entries = (cond_desc & cond_no_break & cond_vol).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.values)[0]
    close_vals = close.values
    canal_min_vals = ind["canal_min"].values
    prev_high_max_vals = ind["prev_high_max"].values

    for i in entry_idx:
        target_up = prev_high_max_vals[i]
        limit = min(n - 1, i + hold_max)
        exit_pos = None
        for j in range(i + 1, limit + 1):
            c = close_vals[j]
            if np.isnan(c):
                continue
            cond_a = (not np.isnan(target_up)) and c > target_up
            stop_level = canal_min_vals[j]
            cond_b = (not np.isnan(stop_level)) and c < stop_level
            if cond_a or cond_b:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limit
        exits.iloc[exit_pos] = True

    return entries, exits