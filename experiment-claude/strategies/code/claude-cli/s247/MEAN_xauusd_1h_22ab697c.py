import pandas as pd
import numpy as np

PARAM_SPACE = {
    "look_n": (6, 30, "int"),
    "drop_k": (0.8, 2.5, "float"),
    "vol_k": (1.1, 3.0, "float"),
    "hold_max": (5, 60, "int"),
    "k_atr": (0.5, 3.0, "float"),
}


def indicators(df, look_n, drop_k, vol_k, hold_max, k_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=24, min_periods=24).mean()

    rolling_high = high.rolling(window=look_n, min_periods=look_n).max()
    rolling_high_prev = rolling_high.shift(1)

    drop_norm = (rolling_high_prev - low) / atr

    vol_avg = volume.rolling(window=100, min_periods=100).mean().shift(1)
    vol_ratio = volume / vol_avg

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    close_prev = close.shift(1)
    absorption = (close_pos > (2.0 / 3.0)) | (close > close_prev)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rolling_high_prev"] = rolling_high_prev
    out["drop_norm"] = drop_norm
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["absorption"] = absorption.astype(float)
    out["close_ref_for_exit"] = rolling_high_prev
    return out


def generate_signals(df, look_n, drop_k, vol_k, hold_max, k_atr):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, look_n, drop_k, vol_k, hold_max, k_atr)

    drop_cond = ind["drop_norm"] > drop_k
    urgency_cond = ind["vol_ratio"] > vol_k
    absorption_cond = ind["absorption"] > 0.5

    entries = drop_cond & urgency_cond & absorption_cond
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    low_vals = low.to_numpy()
    atr_vals = ind["atr"].to_numpy()
    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        entry_close_ref_idx = i - look_n
        if entry_close_ref_idx < 0:
            continue
        target_close = close_vals[entry_close_ref_idx]

        entry_low = low_vals[i]
        entry_atr = atr_vals[i]
        if np.isnan(entry_atr):
            continue
        stop_level = entry_low - k_atr * entry_atr

        end_j = min(n - 1, i + hold_max)
        for j in range(i + 1, end_j + 1):
            if close_vals[j] > target_close:
                exits.iloc[j] = True
                break
            if close_vals[j] < stop_level:
                exits.iloc[j] = True
                break
        else:
            if end_j > i:
                exits.iloc[end_j] = True

    return entries, exits