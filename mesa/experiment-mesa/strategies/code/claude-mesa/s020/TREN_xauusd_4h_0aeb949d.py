import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_slow": (20, 110, "int"),
    "exit_div": (2, 4, "int"),
    "slope_lb": (4, 16, "int"),
    "hold_frac": (1, 2, "int"),
}


def indicators(df, n_slow, exit_div, slope_lb, hold_frac):
    close = df["close"]

    sma_slow = close.rolling(n_slow).mean()

    n_fast = max(4, round(n_slow / exit_div))
    sma_fast = close.rolling(n_fast).mean()

    sma_slow_shifted = sma_slow.shift(slope_lb)
    slope = sma_slow - sma_slow_shifted

    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20).mean()

    hour = df.index.hour
    is_session = pd.Series(hour != 0, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["sma_fast"] = sma_fast
    out["slope"] = slope
    out["atr20"] = atr20
    out["is_session"] = is_session
    return out


def generate_signals(df, n_slow, exit_div, slope_lb, hold_frac):
    close = df["close"]
    n = len(df)

    ind = indicators(df, n_slow, exit_div, slope_lb, hold_frac)
    sma_slow = ind["sma_slow"]
    sma_fast = ind["sma_fast"]
    slope = ind["slope"]
    atr20 = ind["atr20"]
    is_session = ind["is_session"]

    cond_above = close > sma_slow
    cond_slope_up = slope > 0
    entry_raw = cond_above & cond_slope_up & is_session
    entry_raw = entry_raw.fillna(False)

    exit_sma_cond = close < sma_fast
    hold_bars = int(math.ceil(hold_frac * n_slow))

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    sma_fast_cond_vals = exit_sma_cond.fillna(False).values
    atr_vals = atr20.values
    entry_raw_vals = entry_raw.values
    is_session_vals = is_session.values

    in_position = False
    entry_price = np.nan
    entry_idx = -1

    for t in range(n):
        if not in_position:
            if entry_raw_vals[t]:
                entries.iloc[t] = True
                in_position = True
                entry_price = close_vals[t]
                entry_idx = t
        else:
            stop_level = entry_price - 2.0 * atr_vals[t] if not np.isnan(atr_vals[t]) else np.nan

            cond_a = sma_fast_cond_vals[t]
            cond_b = (not np.isnan(stop_level)) and (close_vals[t] < stop_level)
            bars_held = t - entry_idx
            cond_c = bars_held >= hold_bars

            trigger = cond_a or cond_b or cond_c

            if trigger:
                if is_session_vals[t]:
                    exits.iloc[t] = True
                    in_position = False
                    entry_price = np.nan
                    entry_idx = -1
                else:
                    if t + 1 < n:
                        exits.iloc[t + 1] = True
                        in_position = False
                        entry_price = np.nan
                        entry_idx = -1
                    else:
                        exits.iloc[t] = True
                        in_position = False
                        entry_price = np.nan
                        entry_idx = -1

    return entries, exits