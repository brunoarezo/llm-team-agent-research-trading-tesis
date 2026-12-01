import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (10, 60, "int"),
    "look_n": (5, 30, "int"),
    "pull_lo": (0.3, 1.5, "float"),
    "pull_hi": (1.5, 4.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, sma_n, look_n, pull_lo, pull_hi, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma = close.rolling(sma_n).mean()
    sma_ref_periods = max(1, sma_n // 4)
    sma_prev = sma.shift(sma_ref_periods)
    sma_rising = sma > sma_prev

    trend_up = (close > sma) & sma_rising

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    rolling_high = high.rolling(look_n).max()
    pullback_atr = (rolling_high - close) / atr

    absorption = close > df["open"]

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["sma_prev"] = sma_prev
    out["sma_rising"] = sma_rising
    out["trend_up"] = trend_up
    out["atr"] = atr
    out["rolling_high"] = rolling_high
    out["pullback_atr"] = pullback_atr
    out["absorption"] = absorption
    return out


def generate_signals(df, sma_n, look_n, pull_lo, pull_hi, hold_max):
    ind = indicators(df, sma_n, look_n, pull_lo, pull_hi, hold_max)

    trend_up = ind["trend_up"]
    pullback_atr = ind["pullback_atr"]
    absorption = ind["absorption"]
    sma = ind["sma"]
    rolling_high = ind["rolling_high"]

    valid = ind["atr"].notna() & rolling_high.notna() & sma.notna() & ind["sma_prev"].notna()

    depth_ok = (pullback_atr >= pull_lo) & (pullback_atr <= pull_hi)

    entries = trend_up & depth_ok & absorption & valid
    entries = entries.fillna(False)

    n = len(df)
    close = df["close"].values
    sma_vals = sma.values
    target_vals = rolling_high.values

    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.values)
    in_position = False
    pos_start = -1
    pos_target = np.nan

    exits_arr = np.zeros(n, dtype=bool)
    entries_arr = entries.values.copy()

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                pos_start = i
                pos_target = target_vals[i]
        else:
            bars_held = i - pos_start
            hit_target = (not np.isnan(pos_target)) and (close[i] > pos_target)
            trend_broken = (not np.isnan(sma_vals[i])) and (close[i] < sma_vals[i])
            time_up = bars_held >= hold_max

            if hit_target or trend_broken or time_up:
                exits_arr[i] = True
                in_position = False
                pos_start = -1
                pos_target = np.nan
                entries_arr[i] = False

    exits = pd.Series(exits_arr, index=df.index)
    entries = pd.Series(entries_arr, index=df.index)

    return entries, exits