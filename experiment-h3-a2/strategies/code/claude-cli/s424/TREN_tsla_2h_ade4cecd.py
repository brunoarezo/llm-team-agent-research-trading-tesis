import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "mom_window": (5, 35, "int"),
    "mom_z": (0.3, 1.5, "float"),
    "ma_fast": (10, 40, "int"),
    "stop_atr": (2.0, 4.0, "float"),
    "hold_max": (15, 60, "int"),
}


def indicators(df, mom_window, mom_z, ma_fast, stop_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret_n = close / close.shift(mom_window) - 1.0

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr_pct = (tr.rolling(14).mean()) / close

    denom = atr_pct * math.sqrt(mom_window)
    mom_score = ret_n / denom.replace(0.0, np.nan)

    sma_fast = close.rolling(ma_fast).mean()
    sma_fast_prev = sma_fast.shift(mom_window)

    vol_mean50 = volume.rolling(50).mean()
    vol_ratio = volume / vol_mean50.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["atr_pct"] = atr_pct
    out["mom_score"] = mom_score
    out["sma_fast"] = sma_fast
    out["sma_fast_prev"] = sma_fast_prev
    out["vol_ratio"] = vol_ratio
    out["mom_z_thresh"] = mom_z
    return out


def generate_signals(df, mom_window, mom_z, ma_fast, stop_atr, hold_max):
    close = df["close"]
    ind = indicators(df, mom_window, mom_z, ma_fast, stop_atr, hold_max)

    cond_mom = ind["mom_score"] > mom_z
    cond_trend = (close > ind["sma_fast"]) & (ind["sma_fast"] > ind["sma_fast_prev"])
    cond_vol = ind["vol_ratio"] > 1.0

    entries = (cond_mom & cond_trend & cond_vol).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    bars_held = 0
    peak_close = -np.inf
    sma_vals = ind["sma_fast"].values
    close_vals = close.values
    atr_pct_vals = ind["atr_pct"].values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_pos:
            bars_held += 1
            c = close_vals[i]
            if c > peak_close:
                peak_close = c
            sma_i = sma_vals[i]
            atr_abs = atr_pct_vals[i] * c if not np.isnan(atr_pct_vals[i]) else np.nan

            exit_now = False
            if not np.isnan(sma_i) and c < sma_i:
                exit_now = True
            if not exit_now and not np.isnan(atr_abs) and atr_abs > 0:
                if (peak_close - c) > stop_atr * atr_abs:
                    exit_now = True
            if not exit_now and bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits_vals[i] = True
                in_pos = False
                bars_held = 0
                peak_close = -np.inf
        else:
            if entries_vals[i]:
                in_pos = True
                bars_held = 0
                peak_close = close_vals[i]

    exits = pd.Series(exits_vals, index=df.index)
    return entries, exits