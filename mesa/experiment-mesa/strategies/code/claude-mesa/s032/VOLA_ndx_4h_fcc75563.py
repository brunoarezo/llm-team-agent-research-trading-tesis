import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "N": (20, 50, "int"),
    "e_hi": (1.1, 1.5, "float"),
    "hold_max": (2, 8, "int"),
}

N_ATR_FAST = 6
N_ATR_SLOW = 30
QUANTILE = 0.75
REARM_BARS = 3


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, N, e_hi, hold_max):
    close = df["close"]

    tr = _true_range(df)
    atr_fast = tr.rolling(N_ATR_FAST).mean()
    atr_slow = tr.rolling(N_ATR_SLOW).mean()
    atr_ratio = atr_fast / atr_slow

    roll_prev = close.shift(1).rolling(N)
    quantile_hi = roll_prev.quantile(QUANTILE)
    median_val = roll_prev.median()

    price_event = close > quantile_hi
    rank_gate = atr_ratio.shift(1) > e_hi

    out = pd.DataFrame(index=df.index)
    out["atr_fast"] = atr_fast
    out["atr_slow"] = atr_slow
    out["atr_ratio"] = atr_ratio
    out["quantile_hi"] = quantile_hi
    out["median_val"] = median_val
    out["price_event"] = price_event
    out["rank_gate"] = rank_gate
    return out


def generate_signals(df, N, e_hi, hold_max):
    close = df["close"]
    idx = df.index
    n = len(df)

    ind = indicators(df, N, e_hi, hold_max)
    price_event = ind["price_event"]
    price_event_prev = price_event.shift(1).fillna(False).astype(bool)
    fresh_conquest = price_event & (~price_event_prev)

    rank_gate = ind["rank_gate"].fillna(False).astype(bool)

    median_val = ind["median_val"]

    hour = idx.hour if hasattr(idx, "hour") else pd.Series(idx).dt.hour.values
    hour = pd.Series(hour, index=idx)
    operable = hour != 0

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    valid = df["close"].notna()

    raw_signal = fresh_conquest & rank_gate & operable & valid

    last_signal_bar = -10**9
    in_position = False
    entry_bar_idx = -1

    close_vals = close.values
    median_vals = median_val.values
    operable_vals = operable.values
    raw_signal_vals = raw_signal.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for t in range(n):
        if not in_position:
            # re-arm gate: no signal emitted if there was a signal in any
            # of the previous REARM_BARS bars (based on actual emitted entries)
            can_signal = (t - last_signal_bar) > REARM_BARS
            if raw_signal_vals[t] and operable_vals[t] and can_signal:
                entries_arr[t] = True
                last_signal_bar = t
                in_position = True
                entry_bar_idx = t
        else:
            bars_since_entry = t - entry_bar_idx
            cond_time = bars_since_entry >= hold_max
            cond_price = False
            if not np.isnan(median_vals[t]):
                cond_price = close_vals[t] < median_vals[t]
            should_exit = cond_time or cond_price
            if should_exit and operable_vals[t]:
                exits_arr[t] = True
                in_position = False
                entry_bar_idx = -1

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)

    return entries, exits