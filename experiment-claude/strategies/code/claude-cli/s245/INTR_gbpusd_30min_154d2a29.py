import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (14, 20, "int"),
    "ventana_h": (2, 6, "int"),
    "k": (2, 10, "int"),
    "disloc_atr": (0.5, 3.0, "float"),
    "vol_mult": (0.5, 1.5, "float"),
}


def indicators(df, hora_ini, ventana_h, k, disloc_atr, vol_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    ret_k = close - close.shift(k)
    disloc_norm = ret_k / atr

    vol_median = volume.rolling(window=100, min_periods=100).median()
    vol_ratio = volume / vol_median

    hour = df.index.hour
    hora_fin = (hora_ini + ventana_h) % 24
    if hora_ini < hora_fin:
        in_window = (hour >= hora_ini) & (hour < hora_fin)
    else:
        in_window = (hour >= hora_ini) | (hour < hora_fin)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_k"] = ret_k
    out["disloc_norm"] = disloc_norm
    out["vol_ratio"] = vol_ratio
    out["in_window"] = in_window.astype(float)
    out["prev_level"] = close.shift(k)
    return out


def generate_signals(df, hora_ini, ventana_h, k, disloc_atr, vol_mult):
    ind = indicators(df, hora_ini, ventana_h, k, disloc_atr, vol_mult)
    close = df["close"]

    in_window = ind["in_window"] > 0.5
    disloc_ok = ind["disloc_norm"] < -disloc_atr
    vol_ok = ind["vol_ratio"] <= vol_mult

    entries = in_window & disloc_ok & vol_ok
    entries = entries.fillna(False)

    hold_max = k
    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    prev_level_at_entry = np.nan
    window_arr = in_window.values
    close_arr = close.values
    prev_level_arr = ind["prev_level"].values
    entries_arr = entries.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            recovered = (not np.isnan(prev_level_at_entry)) and (close_arr[i] >= prev_level_at_entry)
            left_window_expired = (not window_arr[i]) and bars_held >= hold_max
            timed_out = bars_held >= hold_max
            if recovered or left_window_expired or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                prev_level_at_entry = np.nan
        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            prev_level_at_entry = prev_level_arr[i]

    entries = entries & (~exits)
    return entries, exits