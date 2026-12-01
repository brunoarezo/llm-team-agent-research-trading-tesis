import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_vol": (15, 45, "int"),
    "k_sigma": (1.2, 2.6, "float"),
    "q_vol": (1.3, 3.0, "float"),
    "hold_max": (4, 24, "int"),
    "stop_mult": (0.2, 1.2, "float"),
}


def indicators(df, n_vol, k_sigma, q_vol, hold_max, stop_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close / close.shift(1) - 1

    # sigma de retornos en ventana de n_vol barras, desplazada una barra
    # (no incluye la barra actual)
    sigma = ret.rolling(n_vol).std().shift(1)

    # mediana de volumen de tics en ventana de n_vol barras, desplazada
    vol_median = volume.rolling(n_vol).median().shift(1)
    vol_ratio = volume / vol_median

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng  # 0 = cierre en el low, 1 = cierre en el high

    mid_range = (high + low) / 2.0
    half_amp = (high - low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sigma"] = sigma
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["mid_range"] = mid_range
    out["half_amp"] = half_amp
    out["capitulation_thresh"] = -k_sigma * sigma
    return out


def generate_signals(df, n_vol, k_sigma, q_vol, hold_max, stop_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, n_vol, k_sigma, q_vol, hold_max, stop_mult)
    ret = ind["ret"]
    sigma = ind["sigma"]
    vol_ratio = ind["vol_ratio"]
    close_pos = ind["close_pos"]

    cond_drop = ret < (-k_sigma * sigma)
    cond_vol = vol_ratio > q_vol
    cond_close = close_pos < (1.0 / 3.0)

    raw_entry = cond_drop & cond_vol & cond_close
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_mid = np.nan
    entry_half_amp = np.nan
    entry_low = np.nan
    entry_sigma = np.nan

    close_vals = close.values
    low_vals = low.values
    high_vals = high.values
    sigma_vals = sigma.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                in_position = True
                entry_idx = i
                entry_mid = (high_vals[i] + low_vals[i]) / 2.0
                entry_half_amp = (high_vals[i] - low_vals[i]) / 2.0
                entry_low = low_vals[i]
                entry_sigma = sigma_vals[i] if not math.isnan(sigma_vals[i]) else 0.0
                entries.iloc[i] = True
        else:
            bars_held = i - entry_idx
            target = entry_mid + 0.5 * entry_half_amp
            stop_level = entry_low - stop_mult * entry_sigma

            hit_target = close_vals[i] > target
            hit_time = bars_held >= hold_max
            hit_stop = close_vals[i] < stop_level

            if hit_target or hit_time or hit_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits