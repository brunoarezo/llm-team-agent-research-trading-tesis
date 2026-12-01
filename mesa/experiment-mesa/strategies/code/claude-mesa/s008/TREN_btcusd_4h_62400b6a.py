import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w": (10, 40, "int"),
    "d_atr": (0.5, 2.5, "float"),
    "vr": (0.4, 1.0, "float"),
    "tp_mult": (1.5, 3.5, "float"),
    "hold_max": (8, 24, "int"),
}


def _atr14(df):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()
    return atr


def indicators(df, w, d_atr, vr, tp_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    atr14 = _atr14(df)

    n = len(df)
    p_idx = np.full(n, -1, dtype=int)
    q_idx = np.full(n, -1, dtype=int)
    impulse_vol_mean = np.full(n, np.nan)
    pullback_vol_mean = np.full(n, np.nan)
    high_p = np.full(n, np.nan)

    high_vals = high.values
    low_vals = low.values
    vol_vals = volume.values

    for t in range(n):
        start = t - w
        if start < 0:
            start = 0
        if t - start < 4:
            continue
        window_high = high_vals[start:t + 1]
        window_low = low_vals[start:t + 1]
        p_local = int(np.argmax(window_high))
        q_local = int(np.argmin(window_low))
        p = start + p_local
        q = start + q_local
        p_idx[t] = p
        q_idx[t] = q
        high_p[t] = high_vals[p]

        if q < p and (p - q) >= 3:
            impulse_slice = vol_vals[q + 1:p + 1]
            if impulse_slice.size > 0:
                impulse_vol_mean[t] = impulse_slice.mean()
        if p < t:
            pullback_slice = vol_vals[p + 1:t + 1]
            if pullback_slice.size > 0:
                pullback_vol_mean[t] = pullback_slice.mean()

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["p_idx"] = p_idx
    out["q_idx"] = q_idx
    out["high_p"] = high_p
    out["impulse_vol_mean"] = impulse_vol_mean
    out["pullback_vol_mean"] = pullback_vol_mean
    out["retrace_level"] = out["high_p"] - d_atr * atr14
    with np.errstate(invalid="ignore", divide="ignore"):
        out["vol_ratio"] = out["pullback_vol_mean"] / out["impulse_vol_mean"]
    out["close"] = close
    return out


def generate_signals(df, w, d_atr, vr, tp_mult, hold_max):
    ind = indicators(df, w, d_atr, vr, tp_mult, hold_max)

    n = len(df)
    close = df["close"]
    atr14 = ind["atr14"]

    p_idx = ind["p_idx"].values
    q_idx = ind["q_idx"].values
    impulse_vol_mean = ind["impulse_vol_mean"].values
    pullback_vol_mean = ind["pullback_vol_mean"].values
    retrace_level = ind["retrace_level"].values
    close_vals = close.values
    atr_vals = atr14.values

    idx = df.index
    try:
        hours = idx.hour
        has_hour = True
    except Exception:
        has_hour = False
        hours = np.zeros(n)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    for t in range(n):
        tradable = (not has_hour) or (hours[t] != 0)

        if in_position:
            bars_held += 1
            if tradable:
                target = entry_price * (1 + tp_mult * entry_atr / entry_price)
                stop = entry_price * (1 - 0.5 * tp_mult * entry_atr / entry_price)
                c = close_vals[t]
                if c >= target or c <= stop or bars_held >= hold_max:
                    exits[t] = True
                    in_position = False
                    entry_price = np.nan
                    entry_atr = np.nan
                    bars_held = 0
            continue

        if not tradable:
            continue

        p = p_idx[t]
        q = q_idx[t]
        if p < 0 or q < 0:
            continue
        if not (q < p and (p - q) >= 3):
            continue
        if not (p < t):
            continue

        atr_t = atr_vals[t]
        if np.isnan(atr_t):
            continue

        if not (close_vals[t] <= retrace_level[t]):
            continue

        imp_mean = impulse_vol_mean[t]
        pull_mean = pullback_vol_mean[t]
        if np.isnan(imp_mean) or imp_mean <= 0:
            continue
        if np.isnan(pull_mean):
            continue
        if not (pull_mean <= vr * imp_mean):
            continue

        entries[t] = True
        in_position = True
        entry_price = close_vals[t]
        entry_atr = atr_t
        bars_held = 0

    entries_s = pd.Series(entries, index=idx)
    exits_s = pd.Series(exits, index=idx)
    return entries_s, exits_s