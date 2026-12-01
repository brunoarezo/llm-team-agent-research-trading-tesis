import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "trend_len": (10, 60, "int"),
    "fast_len": (3, 15, "int"),
    "atr_len": (5, 30, "int"),
    "disp_z": (0.3, 2.5, "float"),
    "max_hold": (3, 20, "int"),
}


def indicators(df, trend_len, fast_len, atr_len, disp_z, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_len).mean()
    sma_trend_ref = sma_trend.shift(trend_len)
    sma_fast = close.rolling(fast_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    disp_norm = (sma_fast - close) / atr

    min_struct = low.rolling(trend_len).min()
    min_struct_prev = min_struct.shift(1)

    rolling_high_fast = high.rolling(fast_len).max()
    drawdown_from_high = rolling_high_fast - close

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_trend_ref"] = sma_trend_ref
    out["sma_fast"] = sma_fast
    out["atr"] = atr
    out["disp_norm"] = disp_norm
    out["min_struct_prev"] = min_struct_prev
    out["drawdown_from_high"] = drawdown_from_high
    out["drawdown_limit"] = disp_z * 4.0 * atr
    return out


def generate_signals(df, trend_len, fast_len, atr_len, disp_z, max_hold):
    ind = indicators(df, trend_len, fast_len, atr_len, disp_z, max_hold)
    close = df["close"]
    low = df["low"]

    trend_intact = (close > ind["sma_trend"]) & (ind["sma_trend"] > ind["sma_trend_ref"])
    displaced = ind["disp_norm"] > disp_z
    structure_ok = low > ind["min_struct_prev"]
    not_collapse = ind["drawdown_from_high"] <= ind["drawdown_limit"]

    valid = (
        ind["sma_trend"].notna()
        & ind["sma_trend_ref"].notna()
        & ind["sma_fast"].notna()
        & ind["atr"].notna()
        & ind["min_struct_prev"].notna()
        & (ind["atr"] > 0)
    )

    entries = trend_intact & displaced & structure_ok & not_collapse & valid
    entries = entries.fillna(False)

    exit_recover_fast = close > ind["sma_fast"]
    exit_lose_trend = close < ind["sma_trend"]
    exit_signal = (exit_recover_fast | exit_lose_trend).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_arr = exit_signal.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_arr[i] or bars_in_trade >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits