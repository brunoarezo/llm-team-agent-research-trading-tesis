import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_fast": (10, 30, "int"),
    "trend_slow": (60, 180, "int"),
    "stop_atr": (2.0, 4.0, "float"),
    "hold_max": (40, 90, "int"),
}


def indicators(df, trend_fast, trend_slow, stop_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ma_fast = close.rolling(trend_fast).mean()
    ma_slow = close.rolling(trend_slow).mean()

    mom_fast = close.pct_change(trend_fast)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_fast = tr.rolling(trend_fast).mean()

    out = pd.DataFrame(index=df.index)
    out["ma_fast"] = ma_fast
    out["ma_slow"] = ma_slow
    out["mom_fast"] = mom_fast
    out["atr_fast"] = atr_fast
    out["close"] = close
    return out


def generate_signals(df, trend_fast, trend_slow, stop_atr, hold_max):
    ind = indicators(df, trend_fast, trend_slow, stop_atr, hold_max)
    close = df["close"]

    ma_fast = ind["ma_fast"]
    ma_slow = ind["ma_slow"]
    mom_fast = ind["mom_fast"]
    atr_fast = ind["atr_fast"]

    trend_up = (close > ma_slow) & (ma_fast > ma_slow) & (mom_fast > 0)

    entries = trend_up.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = None
    peak_since_entry = -np.inf

    ma_fast_vals = ma_fast.values
    ma_slow_vals = ma_slow.values
    close_vals = close.values
    atr_vals = atr_fast.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            peak_since_entry = max(peak_since_entry, close_vals[i])

            cross_down = (
                not np.isnan(ma_fast_vals[i])
                and not np.isnan(ma_slow_vals[i])
                and ma_fast_vals[i] < ma_slow_vals[i]
            )

            stop_hit = (
                not np.isnan(atr_vals[i])
                and close_vals[i] < (peak_since_entry - stop_atr * atr_vals[i])
            )

            hold_exceeded = (i - entry_idx) >= hold_max

            if cross_down or stop_hit or hold_exceeded:
                exits.iloc[i] = True
                in_position = False
                entry_idx = None
                peak_since_entry = -np.inf
        else:
            if entries_vals[i]:
                in_position = True
                entry_idx = i
                peak_since_entry = close_vals[i]

    return entries, exits