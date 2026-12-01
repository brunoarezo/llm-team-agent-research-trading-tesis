import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (5, 25, "int"),
    "a": (0.2, 2.0, "float"),
    "hold_mult": (1.5, 8.0, "float"),
}


def indicators(df, k, a, hold_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    m = close - close.shift(k)
    acc = m - m.shift(k)
    atr_lag = atr.shift(k)
    threshold = a * atr_lag * math.sqrt(k)
    cond = acc >= threshold

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["m"] = m
    out["acc"] = acc
    out["atr_lag"] = atr_lag
    out["threshold"] = threshold
    out["cond"] = cond.fillna(False).astype(bool)
    return out


def generate_signals(df, k, a, hold_mult):
    ind = indicators(df, k, a, hold_mult)

    cond = ind["cond"].astype(bool)
    cond_prev = cond.shift(1).fillna(False).astype(bool)
    cross = cond & (~cond_prev)

    idx = df.index
    if hasattr(idx, "hour"):
        hours = np.asarray(idx.hour)
    else:
        hours = np.asarray(pd.to_datetime(idx).hour)
    is_midnight = (hours == 0)

    cross = cross & pd.Series(~is_midnight, index=df.index)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_arr = df["close"].to_numpy()
    low_arr = df["low"].to_numpy()
    atr_arr = ind["atr"].to_numpy()
    cross_arr = cross.to_numpy()

    hold_bars_n = max(1, int(round(hold_mult * k)))

    in_position = False
    pending_exit = False
    entry_idx = -1
    P0 = 0.0
    A0 = 0.0

    for i in range(n):
        if in_position:
            if pending_exit:
                if not is_midnight[i]:
                    exits.iloc[i] = True
                    in_position = False
                    pending_exit = False
            else:
                a0_valid = not np.isnan(A0)
                stop_hit = a0_valid and (low_arr[i] <= (P0 - 2.5 * A0))
                time_hit = (i - entry_idx) >= hold_bars_n
                if stop_hit or time_hit:
                    if is_midnight[i]:
                        pending_exit = True
                    else:
                        exits.iloc[i] = True
                        in_position = False

        if (not in_position) and (not pending_exit) and cross_arr[i]:
            atr_val = atr_arr[i]
            if not np.isnan(atr_val):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                P0 = close_arr[i]
                A0 = atr_val

    return entries, exits