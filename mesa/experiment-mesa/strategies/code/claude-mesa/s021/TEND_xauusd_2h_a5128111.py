import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (10, 32, "int"),
    "a": (0.2, 1.1, "float"),
    "hold_mult": (2.0, 5.0, "float"),
}


def _atr(df, period=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window=period, min_periods=period).mean()


def indicators(df, k, a, hold_mult):
    close = df["close"]

    atr = _atr(df, 14)
    atr_lag = atr.shift(k)

    s = close - close.shift(k)
    threshold = a * atr_lag * math.sqrt(k)

    cond = s >= threshold

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_lag"] = atr_lag
    out["s"] = s
    out["threshold"] = threshold
    out["cond"] = cond.astype(float)
    return out


def generate_signals(df, k, a, hold_mult):
    close = df["close"]
    low = df["low"]
    idx = df.index
    n = len(df)

    atr = _atr(df, 14)
    atr_lag = atr.shift(k)

    s = close - close.shift(k)
    threshold = a * atr_lag * math.sqrt(k)

    cond = s >= threshold
    cond = cond.fillna(False)

    cond_prev = cond.shift(1).fillna(False)

    is_midnight = pd.Series(False, index=idx)
    try:
        hours = idx.hour
        is_midnight = pd.Series(hours == 0, index=idx)
    except AttributeError:
        pass

    raw_entry = cond & (~cond_prev)
    raw_entry = raw_entry & (~is_midnight)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    close_arr = close.values
    low_arr = low.values
    atr_arr = atr.values
    midnight_arr = is_midnight.values
    entry_arr = raw_entry.values

    hold_bars = max(1, int(round(hold_mult * k)))

    in_position = False
    p0 = np.nan
    a0 = np.nan
    entry_i = -1

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                in_position = True
                entry_i = i
                p0 = close_arr[i]
                a0 = atr_arr[i]
                entries.iloc[i] = True
        else:
            bars_held = i - entry_i
            stop_price = p0 - 2.5 * a0
            stop_hit = (not np.isnan(a0)) and (low_arr[i] <= stop_price)
            time_hit = bars_held >= hold_bars

            if stop_hit or time_hit:
                if midnight_arr[i]:
                    continue
                exits.iloc[i] = True
                in_position = False
                p0 = np.nan
                a0 = np.nan
                entry_i = -1

    return entries, exits