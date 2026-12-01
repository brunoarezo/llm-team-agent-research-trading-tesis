import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (10, 40, "int"),
    "ma_slow": (40, 120, "int"),
    "k_pull": (0.5, 2.0, "float"),
    "atr_period": (7, 28, "int"),
    "hold_max": (5, 30, "int"),
}


def indicators(df, ma_fast, ma_slow, k_pull, atr_period, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_fast = close.rolling(ma_fast).mean()
    sma_slow = close.rolling(ma_slow).mean()

    slow_slope_ok = (sma_slow > sma_slow.shift(ma_slow)).astype(float)
    uptrend = ((sma_fast > sma_slow) & (slow_slope_ok == 1.0)).astype(float)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    pullback_dist = (sma_fast - close) / atr.replace(0, np.nan)

    turn_up = (close > close.shift(1)).astype(float)

    exit_level = sma_fast + 0.5 * atr

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["atr"] = atr
    out["uptrend"] = uptrend
    out["pullback_dist"] = pullback_dist
    out["turn_up"] = turn_up
    out["exit_level"] = exit_level
    return out


def generate_signals(df, ma_fast, ma_slow, k_pull, atr_period, hold_max):
    close = df["close"]
    ind = indicators(df, ma_fast, ma_slow, k_pull, atr_period, hold_max)

    uptrend = ind["uptrend"] == 1.0
    pullback_ok = ind["pullback_dist"] >= k_pull
    turn_up = ind["turn_up"] == 1.0

    entries = (uptrend & pullback_ok & turn_up).fillna(False)

    struct_invalid = close < ind["sma_slow"]
    recovered = close > ind["exit_level"]

    exits_signal = (struct_invalid | recovered).fillna(False)

    entries = entries.astype(bool)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entries_vals = entries.to_numpy()
    exit_signal_vals = exits_signal.to_numpy()
    exits_vals = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_in_pos += 1
            if exit_signal_vals[i] or bars_in_pos >= hold_max:
                exits_vals[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entries_vals[i]:
                in_position = True
                bars_in_pos = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits