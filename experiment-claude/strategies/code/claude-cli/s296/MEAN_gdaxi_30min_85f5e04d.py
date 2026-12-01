import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (14, 16, "int"),
    "hora_fin": (16, 18, "int"),
    "k": (2, 8, "int"),
    "mult": (0.3, 2.0, "float"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, hora_ini, hora_fin, k, mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr_n = 14
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    ret_k = close / close.shift(k) - 1
    atr_frac = atr / close
    atr_frac_med = atr_frac.expanding(min_periods=500).median()

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    hour = pd.Series(df.index.hour, index=df.index)
    in_window = (hour >= hora_ini) & (hour < hora_fin)

    high_k = high.rolling(k, min_periods=k).max().shift(1)

    out = pd.DataFrame({
        "atr": atr,
        "ret_k": ret_k,
        "atr_frac": atr_frac,
        "atr_frac_med": atr_frac_med,
        "close_pos": close_pos,
        "in_window": in_window,
        "high_k": high_k,
    }, index=df.index)
    return out


def generate_signals(df, hora_ini, hora_fin, k, mult, hold_bars):
    ind = indicators(df, hora_ini, hora_fin, k, mult, hold_bars)

    cond_a = ind["ret_k"] < -mult * ind["atr_frac"]
    cond_b = ind["close_pos"] > 0.5
    cond_c = ind["atr_frac"] > ind["atr_frac_med"]

    valid = (
        ind["ret_k"].notna()
        & ind["atr_frac"].notna()
        & ind["atr_frac_med"].notna()
        & ind["close_pos"].notna()
    )

    entries = ind["in_window"] & cond_a & cond_b & cond_c & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close = df["close"]
    high_k = ind["high_k"]

    entry_idx = np.flatnonzero(entries.to_numpy())
    for i in entry_idx:
        exit_i = min(i + hold_bars, n - 1)
        exits.iloc[exit_i] = True
        limit = min(i + hold_bars, n - 1)
        for j in range(i + 1, limit + 1):
            hk = high_k.iloc[j]
            if pd.notna(hk) and close.iloc[j] > hk:
                exits.iloc[j] = True
                break

    return entries, exits