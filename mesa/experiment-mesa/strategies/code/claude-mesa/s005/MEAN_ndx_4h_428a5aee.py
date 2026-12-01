import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "drop_mult": (2.0, 5.0, "float"),
    "atr_len": (5, 30, "int"),
    "vol_mult": (0.5, 2.5, "float"),
    "rebound_atr": (1.5, 5.0, "float"),
    "hold_cap": (10, 45, "int"),
}

_WINDOWS = (6, 8, 10, 12)


def _operable_mask(df):
    return df.index.hour != 0


def _compute_atr(sub, atr_len):
    high = sub["high"]
    low = sub["low"]
    close = sub["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(int(atr_len), min_periods=int(atr_len)).mean()
    return atr


def indicators(df, drop_mult, atr_len, vol_mult, rebound_atr, hold_cap):
    mask = _operable_mask(df)
    sub = df.loc[mask]

    close = sub["close"]
    volume = sub["volume"]

    atr = _compute_atr(sub, atr_len)
    vol_median_50 = volume.rolling(50, min_periods=50).median().shift(1)

    out = pd.DataFrame(index=sub.index)
    out["atr"] = atr
    out["vol_median_50"] = vol_median_50

    for k in _WINDOWS:
        atr_k = atr.shift(k)
        drop_k = close - close.shift(k)
        out[f"drop_{k}"] = drop_k
        out[f"atr_k_{k}"] = atr_k
        out[f"drop_threshold_{k}"] = -float(drop_mult) * atr_k
        out[f"vol_threshold"] = float(vol_mult) * vol_median_50

    full = out.reindex(df.index)
    return full


def generate_signals(df, drop_mult, atr_len, vol_mult, rebound_atr, hold_cap):
    mask = _operable_mask(df)
    sub = df.loc[mask]
    idx = sub.index
    n = len(sub)

    close = sub["close"].to_numpy(dtype=float)
    volume = sub["volume"].to_numpy(dtype=float)

    atr_series = _compute_atr(sub, atr_len)
    atr = atr_series.to_numpy(dtype=float)
    vol_median = (
        sub["volume"].rolling(50, min_periods=50).median().shift(1).to_numpy(dtype=float)
    )

    close_s = pd.Series(close)
    atr_s = pd.Series(atr)
    drop = {}
    atr_k_arr = {}
    for k in _WINDOWS:
        drop[k] = (close_s - close_s.shift(k)).to_numpy(dtype=float)
        atr_k_arr[k] = atr_s.shift(k).to_numpy(dtype=float)

    entries_sub = np.zeros(n, dtype=bool)
    exits_sub = np.zeros(n, dtype=bool)

    drop_mult_v = float(drop_mult)
    vol_mult_v = float(vol_mult)
    rebound_atr_v = float(rebound_atr)
    hold_cap_v = int(hold_cap)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    entry_bar = -1

    for t in range(n):
        if not in_position:
            vmed = vol_median[t]
            best_val = -np.inf
            best_k = None
            if not np.isnan(vmed):
                for k in _WINDOWS:
                    if t - k < 0:
                        continue
                    a_k = atr_k_arr[k][t]
                    d = drop[k][t]
                    if np.isnan(a_k) or np.isnan(d):
                        continue
                    cond1 = d <= -drop_mult_v * a_k
                    cond2 = volume[t] >= vol_mult_v * vmed
                    if cond1 and cond2:
                        val = drop_mult_v * a_k
                        if val > best_val:
                            best_val = val
                            best_k = k
            if best_k is not None:
                entries_sub[t] = True
                in_position = True
                entry_price = close[t]
                entry_atr = atr_k_arr[best_k][t]
                entry_bar = t
        else:
            bars_held = t - entry_bar
            cond_target = close[t] >= entry_price + rebound_atr_v * entry_atr
            cond_stop = close[t] <= entry_price - 1.5 * entry_atr
            cond_time = bars_held >= hold_cap_v
            if cond_target or cond_stop or cond_time:
                exits_sub[t] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                entry_bar = -1

    entries_full = pd.Series(False, index=df.index)
    exits_full = pd.Series(False, index=df.index)
    entries_full.loc[idx] = entries_sub
    exits_full.loc[idx] = exits_sub
    return entries_full, exits_full