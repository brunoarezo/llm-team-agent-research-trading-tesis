import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_len": (10, 30, "int"),
    "slow_len": (80, 200, "int"),
    "pull_len": (10, 30, "int"),
    "pull_atr": (1.5, 3.5, "float"),
    "hold_bars": (12, 48, "int"),
}


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_len, min_periods=atr_len).mean()


def indicators(df, fast_len, slow_len, pull_len, pull_atr, hold_bars):
    close = df["close"]
    high = df["high"]

    sma_fast = close.rolling(fast_len, min_periods=fast_len).mean()
    sma_slow = close.rolling(slow_len, min_periods=slow_len).mean()

    atr_len = max(int(pull_len), 1)
    atr = _atr(df, atr_len)

    roll_max_high = high.rolling(pull_len, min_periods=pull_len).max()
    pullback_dist = roll_max_high - close
    pullback_atr = pullback_dist / atr.replace(0, np.nan)

    roll_max_high_prev = roll_max_high.shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["atr"] = atr
    out["roll_max_high"] = roll_max_high
    out["roll_max_high_prev"] = roll_max_high_prev
    out["pullback_dist"] = pullback_dist
    out["pullback_atr"] = pullback_atr
    out["close_above_prev"] = close > close.shift(1)
    return out


def generate_signals(df, fast_len, slow_len, pull_len, pull_atr, hold_bars):
    close = df["close"]
    ind = indicators(df, fast_len, slow_len, pull_len, pull_atr, hold_bars)

    trend_up = (close > ind["sma_slow"]) & (ind["sma_fast"] > ind["sma_slow"])

    shallow_pullback = (close < ind["roll_max_high"]) & \
        (ind["pullback_atr"] >= 0.5) & (ind["pullback_atr"] <= pull_atr)

    turn_up = ind["close_above_prev"]

    entries = (trend_up & shallow_pullback & turn_up).fillna(False)

    exit_trend = (close < ind["sma_slow"]).fillna(False)
    exit_recovered = (close > ind["roll_max_high_prev"]).fillna(False)

    exits = (exit_trend | exit_recovered).fillna(False)

    # Enforce max hold time: force an exit if hold_bars have passed since entry,
    # counting bars since the last True in entries without a hold-based exit yet.
    entries_arr = entries.to_numpy()
    base_exits_arr = exits.to_numpy()
    n = len(entries_arr)
    hold_exit = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0
    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if base_exits_arr[i] or bars_since_entry >= hold_bars:
                hold_exit[i] = True
                in_position = False
                bars_since_entry = 0
        if entries_arr[i] and not in_position:
            in_position = True
            bars_since_entry = 0

    exits_final = pd.Series(hold_exit, index=df.index) | exits

    return entries, exits_final