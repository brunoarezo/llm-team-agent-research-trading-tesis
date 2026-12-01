import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (80, 300, "int"),
    "fast_len": (10, 40, "int"),
    "atr_len": (7, 30, "int"),
    "pullback_z": (0.3, 2.0, "float"),
    "max_hold": (20, 150, "int"),
}


def indicators(df, trend_len, fast_len, atr_len, pullback_z, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_len).mean()
    sma_trend_prev = sma_trend.shift(trend_len)
    sma_fast = close.rolling(fast_len).mean()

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

    pullback_raw = sma_fast - close
    pullback_z_score = pullback_raw / atr.replace(0, np.nan)

    trend_min = low.rolling(trend_len).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_trend_prev"] = sma_trend_prev
    out["sma_fast"] = sma_fast
    out["atr"] = atr
    out["pullback_z_score"] = pullback_z_score
    out["trend_min_prev"] = trend_min
    return out


def generate_signals(df, trend_len, fast_len, atr_len, pullback_z, max_hold):
    close = df["close"]
    ind = indicators(df, trend_len, fast_len, atr_len, pullback_z, max_hold)

    carry_up = (close > ind["sma_trend"]) & (ind["sma_trend"] > ind["sma_trend_prev"])
    pulled_back = close < ind["sma_fast"]
    size_ok = (ind["pullback_z_score"] > pullback_z) & (
        ind["pullback_z_score"] <= 3.0 * pullback_z
    )
    trend_intact = close > ind["trend_min_prev"]

    valid = (
        ind["sma_trend"].notna()
        & ind["sma_trend_prev"].notna()
        & ind["sma_fast"].notna()
        & ind["atr"].notna()
        & ind["trend_min_prev"].notna()
    )

    entries = (carry_up & pulled_back & size_ok & trend_intact & valid).fillna(False)

    exit_recover = (close > ind["sma_fast"]).fillna(False)
    exit_trend_break = (close < ind["sma_trend"]).fillna(False)

    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    exit_recover_arr = exit_recover.to_numpy()
    exit_trend_break_arr = exit_trend_break.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if exit_recover_arr[i] or exit_trend_break_arr[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits