import pandas as pd
import numpy as np

PARAM_SPACE = {
    "slow_ma": (40, 120, "int"),
    "fast_ma": (10, 40, "int"),
    "slope_lag": (5, 20, "int"),
    "pullback_k": (0.3, 2.0, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, slow_ma, fast_ma, slope_lag, pullback_k, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    slow = close.rolling(slow_ma).mean()
    fast = close.rolling(fast_ma).mean()
    slow_slope = slow - slow.shift(slope_lag)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    dist_to_fast = fast - close  # positivo si close está por debajo de fast
    pullback_threshold = pullback_k * atr

    out = pd.DataFrame(index=df.index)
    out["slow_ma"] = slow
    out["fast_ma"] = fast
    out["slow_slope"] = slow_slope
    out["atr"] = atr
    out["dist_to_fast"] = dist_to_fast
    out["pullback_threshold"] = pullback_threshold
    out["exit_level"] = fast + 0.5 * atr
    return out


def generate_signals(df, slow_ma, fast_ma, slope_lag, pullback_k, hold_max):
    close = df["close"]
    ind = indicators(df, slow_ma, fast_ma, slope_lag, pullback_k, hold_max)

    structure_intact = (close > ind["slow_ma"]) & (ind["slow_slope"] > 0)
    shallow_pullback = (
        (close < ind["fast_ma"])
        & (ind["dist_to_fast"] <= ind["pullback_threshold"])
    )
    turn_signal = close > close.shift(1)

    entries = (
        structure_intact
        & shallow_pullback
        & turn_signal
        & ind["slow_ma"].notna()
        & ind["fast_ma"].notna()
        & ind["atr"].notna()
    )

    exit_recovered = close > ind["exit_level"]
    structure_broken = close < ind["slow_ma"]

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_recovered_arr = exit_recovered.to_numpy()
    structure_broken_arr = structure_broken.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if (
                exit_recovered_arr[i]
                or structure_broken_arr[i]
                or bars_in_pos >= hold_max
            ):
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits