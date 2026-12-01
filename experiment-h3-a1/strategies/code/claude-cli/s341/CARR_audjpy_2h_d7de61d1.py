import pandas as pd
import numpy as np

PARAM_SPACE = {
    "slow_ma": (80, 300, "int"),
    "fast_ma": (10, 40, "int"),
    "atr_len": (7, 30, "int"),
    "k_entry": (0.5, 2.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, slow_ma, fast_ma, atr_len, k_entry, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    sma_slow = close.rolling(slow_ma, min_periods=slow_ma).mean()
    sma_fast = close.rolling(fast_ma, min_periods=fast_ma).mean()

    lag = max(int(slow_ma // 2), 1)
    sma_slow_lag = sma_slow.shift(lag)
    slow_slope = sma_slow - sma_slow_lag

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    lower_band = sma_fast - k_entry * atr

    carry_active = (close > sma_slow) & (slow_slope > 0)

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["sma_fast"] = sma_fast
    out["slow_slope"] = slow_slope
    out["atr"] = atr
    out["lower_band"] = lower_band
    out["carry_active"] = carry_active.astype(float)
    out["bar_bearish"] = (close < open_).astype(float)

    return out


def generate_signals(df, slow_ma, fast_ma, atr_len, k_entry, hold_max):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, slow_ma, fast_ma, atr_len, k_entry, hold_max)

    sma_slow = ind["sma_slow"]
    sma_fast = ind["sma_fast"]
    lower_band = ind["lower_band"]
    carry_active = ind["carry_active"].astype(bool)

    prev_close = close.shift(1)
    prev_open = open_.shift(1)
    prev_bearish = prev_close < prev_open
    prev_below_band = prev_close < lower_band.shift(1)

    carry_active_now = carry_active

    entry_raw = carry_active_now & prev_bearish & prev_below_band
    entry_raw = entry_raw.fillna(False)

    exit_recover = close >= sma_fast
    exit_carry_break = close < sma_slow

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entry_vals = entry_raw.to_numpy()
    recover_vals = exit_recover.to_numpy()
    break_vals = exit_carry_break.to_numpy()
    valid_vals = (~sma_fast.isna() & ~sma_slow.isna() & ~lower_band.isna()).to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if valid_vals[i] and entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            do_exit = bool(recover_vals[i]) or bool(break_vals[i]) or (bars_in_pos >= hold_max)
            if do_exit:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits