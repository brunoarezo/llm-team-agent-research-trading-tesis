import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (20, 100, "int"),
    "fast_len": (3, 20, "int"),
    "atr_len": (5, 30, "int"),
    "pullback_z": (0.2, 1.5, "float"),
    "max_hold": (3, 40, "int"),
}


def indicators(df, trend_len, fast_len, atr_len, pullback_z, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    trend_ma = close.rolling(trend_len).mean()
    fast_ma = close.rolling(fast_len).mean()

    trend_ma_prev = trend_ma.shift(trend_len)
    trend_slope_positive = trend_ma > trend_ma_prev

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    pullback_dist = fast_ma - close
    pullback_norm = pullback_dist / atr

    rolling_min_low = low.shift(1).rolling(trend_len).min()

    out = pd.DataFrame(index=df.index)
    out["trend_ma"] = trend_ma
    out["fast_ma"] = fast_ma
    out["trend_slope_positive"] = trend_slope_positive.astype(float)
    out["atr"] = atr
    out["pullback_norm"] = pullback_norm
    out["rolling_min_low"] = rolling_min_low
    return out


def generate_signals(df, trend_len, fast_len, atr_len, pullback_z, max_hold):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, trend_len, fast_len, atr_len, pullback_z, max_hold)

    trend_up = close > ind["trend_ma"]
    trend_slope_positive = ind["trend_slope_positive"] > 0.5
    carry_ok = trend_up & trend_slope_positive

    pullback_present = close < ind["fast_ma"]

    pullback_size_ok = (ind["pullback_norm"] >= pullback_z) & (
        ind["pullback_norm"] <= 3.0 * pullback_z
    )

    structure_intact = low >= ind["rolling_min_low"]

    valid = (
        ind["trend_ma"].notna()
        & ind["fast_ma"].notna()
        & ind["atr"].notna()
        & ind["rolling_min_low"].notna()
    )

    entries = (
        carry_ok
        & pullback_present
        & pullback_size_ok
        & structure_intact
        & valid
    ).fillna(False)

    exit_resolved = close > ind["fast_ma"]
    exit_trend_broken = close < ind["trend_ma"]

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    entry_idx = -1

    entry_arr = entries.to_numpy()
    exit_resolved_arr = exit_resolved.fillna(False).to_numpy()
    exit_trend_broken_arr = exit_trend_broken.fillna(False).to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if exit_resolved_arr[i] or exit_trend_broken_arr[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
        if not in_position and entry_arr[i]:
            in_position = True
            entry_idx = i

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits