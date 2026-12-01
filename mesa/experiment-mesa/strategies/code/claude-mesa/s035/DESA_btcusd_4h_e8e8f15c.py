import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_dip": (0.5, 3.0, "float"),
    "n_anchor": (40, 320, "int"),
    "hold_max": (6, 36, "int"),
}


def indicators(df, k_dip, n_anchor, hold_max):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    sigma1 = log_ret.rolling(window=60, min_periods=60).std(ddof=1)
    r6 = close / close.shift(6) - 1.0
    ancla = close.rolling(window=n_anchor, min_periods=n_anchor).mean()
    sma10 = close.rolling(window=10, min_periods=10).mean()

    threshold = -k_dip * sigma1 * math.sqrt(6)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["sigma1"] = sigma1
    out["r6"] = r6
    out["ancla"] = ancla
    out["sma10"] = sma10
    out["dip_threshold"] = threshold
    out["close"] = close
    return out


def generate_signals(df, k_dip, n_anchor, hold_max):
    ind = indicators(df, k_dip, n_anchor, hold_max)

    close = ind["close"]
    r6 = ind["r6"]
    ancla = ind["ancla"]
    sma10 = ind["sma10"]
    sigma1 = ind["sigma1"]
    threshold = ind["dip_threshold"]

    valid = sigma1.notna() & (sigma1 > 0) & r6.notna() & ancla.notna() & sma10.notna()

    cond_dip = r6 <= threshold
    cond_above_anchor = close >= ancla
    cond_below_sma10 = close < sma10

    entry_signal = valid & cond_dip & cond_above_anchor & cond_below_sma10

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = None

    entry_signal_arr = entry_signal.values
    close_arr = close.values
    sma10_arr = sma10.values

    for i in range(n):
        if not in_position:
            if entry_signal_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            recovered = (not np.isnan(close_arr[i])) and (not np.isnan(sma10_arr[i])) and (close_arr[i] > sma10_arr[i])
            timed_out = bars_held >= hold_max
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = None

    return entries, exits