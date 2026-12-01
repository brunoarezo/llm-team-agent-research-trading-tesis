import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_atr": (0.5, 3.0, "float"),
    "close_pos": (0.1, 0.6, "float"),
    "trend_n": (20, 80, "int"),
    "hold_max": (3, 20, "int"),
    "stop_atr": (0.2, 2.5, "float"),
}


def indicators(df, drop_atr, close_pos, trend_n, hold_max, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()
    atr_prev = atr.shift(1)

    net_drop = open_ - close
    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()

    mid_point = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["atr_prev"] = atr_prev
    out["net_drop"] = net_drop
    out["net_drop_atr_mult"] = net_drop / atr_prev
    out["close_position"] = close_position
    out["sma_trend"] = sma_trend
    out["mid_point"] = mid_point
    return out


def generate_signals(df, drop_atr, close_pos, trend_n, hold_max, stop_atr):
    ind = indicators(df, drop_atr, close_pos, trend_n, hold_max, stop_atr)

    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    n = len(df)

    cond_drop = (close < open_) & (ind["net_drop_atr_mult"] > drop_atr)
    cond_pos = ind["close_position"] < close_pos
    cond_trend = close > ind["sma_trend"]

    raw_signal = (cond_drop & cond_pos & cond_trend).fillna(False).to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_low = low.to_numpy()
    entry_high = high.to_numpy()
    entry_mid = ind["mid_point"].to_numpy()
    entry_atr = ind["atr_prev"].to_numpy()
    close_arr = close.to_numpy()

    in_position = False
    entry_idx = -1
    stop_level = np.nan
    target_level = np.nan
    blocked_until = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = close_arr[i] > target_level
            hit_stop = close_arr[i] < stop_level
            hit_time = bars_held >= hold_max

            if hit_target or hit_stop or hit_time:
                exits[i] = True
                in_position = False
                blocked_until = i + hold_max
            continue

        if i <= blocked_until:
            continue

        if raw_signal[i]:
            entries[i] = True
            in_position = True
            entry_idx = i
            target_level = entry_mid[i]
            stop_level = entry_low[i] - stop_atr * entry_atr[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s