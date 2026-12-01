import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w": (6, 30, "int"),
    "w_vol": (15, 70, "int"),
    "d_min": (0.3, 1.8, "float"),
    "tp_mult": (1.0, 3.0, "float"),
    "hold_max": (4, 15, "int"),
}


def indicators(df, w, w_vol, d_min, tp_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    r = np.log(close / prev_close)

    med_vol = volume.shift(1).rolling(window=w_vol, min_periods=w_vol).median()
    part = volume / med_vol

    is_high = (part >= 1.0).astype(float)
    is_low = (part < 1.0).astype(float)

    r_high = r * is_high
    r_low = r * is_low

    L = r_high.rolling(window=w, min_periods=w).sum()
    T = r_low.rolling(window=w, min_periods=w).sum()
    nH = is_high.rolling(window=w, min_periods=w).sum()

    sigma_w = r.rolling(window=w, min_periods=w).std(ddof=0)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_w = tr.rolling(window=w, min_periods=w).mean()

    threshold = d_min * sigma_w * np.sqrt(nH)

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["part"] = part
    out["is_high"] = is_high
    out["is_low"] = is_low
    out["L"] = L
    out["T"] = T
    out["nH"] = nH
    out["sigma_w"] = sigma_w
    out["atr_w"] = atr_w
    out["threshold"] = threshold
    return out


def generate_signals(df, w, w_vol, d_min, tp_mult, hold_max):
    close = df["close"]
    low = df["low"]
    idx = df.index
    n = len(df)

    ind = indicators(df, w, w_vol, d_min, tp_mult, hold_max)
    L = ind["L"]
    T = ind["T"]
    nH = ind["nH"]
    threshold = ind["threshold"]
    atr_w = ind["atr_w"]

    is_operable = pd.Series(True, index=idx)
    if hasattr(idx, "hour"):
        is_operable = pd.Series(idx.hour != 0, index=idx)

    cond_nh = nH >= 3
    cond_L = L >= threshold
    cond_T = T <= 0.0

    raw_signal = cond_nh & cond_L & cond_T & is_operable
    raw_signal = raw_signal.fillna(False)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    close_vals = close.values
    low_vals = low.values
    atr_vals = atr_w.values
    operable_vals = is_operable.values
    signal_vals = raw_signal.values

    in_position = False
    entry_price = 0.0
    entry_low = 0.0
    entry_tp = 0.0
    bars_since_entry = 0
    pending_exit = False

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_since_entry += 1

            can_act_now = operable_vals[i]

            hit_target = close_vals[i] >= entry_tp
            hit_break = close_vals[i] < entry_low
            hit_time = bars_since_entry >= hold_max

            if (hit_target or hit_break or hit_time):
                if can_act_now:
                    exits_arr[i] = True
                    in_position = False
                else:
                    pending_exit = True
            elif pending_exit and can_act_now:
                exits_arr[i] = True
                in_position = False
                pending_exit = False

        if not in_position and signal_vals[i]:
            if not np.isnan(atr_vals[i]):
                entries_arr[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_low = low_vals[i]
                entry_tp = entry_price + tp_mult * atr_vals[i]
                bars_since_entry = 0
                pending_exit = False

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)

    return entries, exits