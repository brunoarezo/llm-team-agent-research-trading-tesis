import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (30, 150, "int"),
    "ma_slope_lb": (5, 30, "int"),
    "lookback": (5, 30, "int"),
    "pct_retro": (0.001, 0.02, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, ma_largo, ma_slope_lb, lookback, pct_retro, hold_bars):
    close = df["close"]
    high = df["high"]

    sma_largo = close.rolling(ma_largo).mean()
    sma_largo_prev = sma_largo.shift(ma_slope_lb)

    roll_high = high.rolling(lookback).max()
    roll_high_prev = high.shift(1).rolling(lookback).max()

    hour = df.index.hour
    europe_session = pd.Series(
        (hour >= 7) & (hour <= 11), index=df.index
    )

    retro_low = roll_high_prev * (1 - pct_retro)

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["sma_largo"] = sma_largo
    out["sma_largo_prev"] = sma_largo_prev
    out["roll_high_prev"] = roll_high_prev
    out["retro_low"] = retro_low
    out["europe_session"] = europe_session.astype(float)
    out["uptrend"] = ((close > sma_largo) & (sma_largo > sma_largo_prev)).astype(float)
    out["shallow_retro"] = (
        (close < roll_high_prev) & (close > retro_low)
    ).astype(float)

    return out


def generate_signals(df, ma_largo, ma_slope_lb, lookback, pct_retro, hold_bars):
    close = df["close"]
    high = df["high"]

    sma_largo = close.rolling(ma_largo).mean()
    sma_largo_prev = sma_largo.shift(ma_slope_lb)

    roll_high_prev = high.shift(1).rolling(lookback).max()
    retro_low = roll_high_prev * (1 - pct_retro)

    hour = df.index.hour
    europe_session = (hour >= 7) & (hour <= 11)

    uptrend = (close > sma_largo) & (sma_largo > sma_largo_prev)
    shallow_retro = (close < roll_high_prev) & (close > retro_low)

    valid = sma_largo.notna() & sma_largo_prev.notna() & roll_high_prev.notna()

    entries = uptrend & shallow_retro & europe_session & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    trend_broken = (close < sma_largo).fillna(False)
    target_hit = (close > roll_high_prev).fillna(False)

    in_position = False
    bars_in_pos = 0
    entry_idx = -1

    entries_arr = entries.to_numpy()
    trend_broken_arr = trend_broken.to_numpy()
    target_hit_arr = target_hit.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            time_exit = bars_in_pos >= hold_bars
            if trend_broken_arr[i] or target_hit_arr[i] or time_exit:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_pos = 0
                entry_idx = i

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits