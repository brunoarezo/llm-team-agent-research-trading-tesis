import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_sig": (50, 150, "int"),
    "drop_z": (1.5, 3.5, "float"),
    "vol_mult": (1.2, 3.5, "float"),
    "tp_sig": (0.8, 2.5, "float"),
    "hold_max": (6, 24, "int"),
}

_K = 3
_ABS_TOL = 0.1
_STOP_SIG = 2.0
_ATR_N = 14


def indicators(df, n_sig, drop_z, vol_mult, tp_sig, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    r = np.log(close / close.shift(1))
    sigma = r.rolling(n_sig).std()

    k_sum_r = r.rolling(_K).sum()
    drop_threshold = -drop_z * sigma * math.sqrt(_K)

    vol_sma = volume.rolling(n_sig).mean()
    vol_ratio = volume / vol_sma

    k_low = low.rolling(_K).min()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(_ATR_N).mean()

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["sigma"] = sigma
    out["k_sum_r"] = k_sum_r
    out["drop_threshold"] = drop_threshold
    out["vol_ratio"] = vol_ratio
    out["k_low"] = k_low
    out["atr"] = atr
    out["close_above_klow"] = close - (k_low + _ABS_TOL * atr)

    return out


def generate_signals(df, n_sig, drop_z, vol_mult, tp_sig, hold_max):
    close = df["close"]
    n = len(df)

    ind = indicators(df, n_sig, drop_z, vol_mult, tp_sig, hold_max)

    cond_drop = ind["k_sum_r"] < ind["drop_threshold"]
    cond_vol = ind["vol_ratio"] > vol_mult
    cond_confirm = ind["close_above_klow"] > 0

    signal_prev = (cond_drop & cond_vol & cond_confirm).shift(1).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    sigma_abs_arr = (ind["sigma"] * close).values
    close_arr = close.values
    signal_arr = signal_prev.values

    in_position = False
    entry_price = 0.0
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if signal_arr[i]:
                sig_abs = sigma_abs_arr[i - 1] if i > 0 else np.nan
                if not np.isnan(sig_abs) and sig_abs > 0:
                    entries.iloc[i] = True
                    in_position = True
                    entry_price = close_arr[i]
                    entry_idx = i
        else:
            sig_abs_entry = sigma_abs_arr[entry_idx] if entry_idx >= 0 else np.nan
            if np.isnan(sig_abs_entry):
                sig_abs_entry = 0.0
            tp_price = entry_price + tp_sig * sig_abs_entry
            stop_price = entry_price - _STOP_SIG * sig_abs_entry
            bars_held = i - entry_idx

            hit_tp = close_arr[i] >= tp_price
            hit_stop = close_arr[i] < stop_price
            hit_time = bars_held >= hold_max

            if hit_tp or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_price = 0.0
                entry_idx = -1

    return entries, exits