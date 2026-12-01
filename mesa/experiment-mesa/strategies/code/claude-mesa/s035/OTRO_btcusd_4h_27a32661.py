import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_gap": (1.0, 1.6, "float"),
    "vr_max": (0.4, 0.85, "float"),
    "hold_max": (6, 14, "int"),
}


def indicators(df, k_gap, vr_max, hold_max):
    close = df["close"]
    volume = df["volume"]

    pv = close * volume
    sum_pv = pv.rolling(window=90, min_periods=90).sum()
    sum_v = volume.rolling(window=90, min_periods=90).sum()
    vwap90 = sum_pv / sum_v.clip(lower=1e-8)

    gap = (vwap90 - close) / vwap90.clip(lower=1e-8)

    gap_std_hist = gap.shift(1).rolling(window=250, min_periods=250).std(ddof=0)
    z_gap = gap / gap_std_hist.clip(lower=1e-8)

    log_ret = np.log(close / close.shift(1))

    var_short = log_ret.rolling(window=12, min_periods=12).var(ddof=0)
    var_long_full = log_ret.rolling(window=96, min_periods=96).var(ddof=0)
    var_long = var_long_full.shift(12)

    vr = var_short / var_long.clip(lower=1e-8)

    sma10 = close.rolling(window=10, min_periods=10).mean()

    out = pd.DataFrame(index=df.index)
    out["vwap90"] = vwap90
    out["gap"] = gap
    out["z_gap"] = z_gap
    out["vr"] = vr
    out["sma10"] = sma10
    return out


def generate_signals(df, k_gap, vr_max, hold_max):
    ind = indicators(df, k_gap=k_gap, vr_max=vr_max, hold_max=hold_max)
    close = df["close"]
    z_gap = ind["z_gap"]
    vr = ind["vr"]
    sma10 = ind["sma10"]

    valid = z_gap.notna() & vr.notna()

    raw_entry_cond = valid & (z_gap >= k_gap) & (vr <= vr_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    position_open = False
    entry_idx = None

    for i in range(n):
        if not position_open:
            if i > 0 and raw_entry_cond.iloc[i - 1]:
                entries.iloc[i] = True
                position_open = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            close_above_sma = (
                pd.notna(sma10.iloc[i - 1]) if i - 1 >= 0 else False
            )
            exit_signal_cross = False
            if i > 0 and pd.notna(sma10.iloc[i - 1]):
                exit_signal_cross = close.iloc[i - 1] > sma10.iloc[i - 1]

            exit_hold = bars_held >= hold_max

            if exit_signal_cross or exit_hold:
                exits.iloc[i] = True
                position_open = False
                entry_idx = None

    return entries, exits