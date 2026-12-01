import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_ma": (40, 300, "int"),
    "breakout_len": (8, 50, "int"),
    "trail_atr": (1.5, 6.0, "float"),
    "max_hold": (40, 200, "int"),
}


def indicators(df, trend_ma, breakout_len, trail_atr, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_ma, min_periods=trend_ma).mean()

    rolling_max_close = close.rolling(breakout_len, min_periods=breakout_len).max()
    is_breakout_close = (close >= rolling_max_close) & close.notna() & rolling_max_close.notna()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["rolling_max_close"] = rolling_max_close
    out["is_breakout_close"] = is_breakout_close.astype(float)
    out["atr"] = atr
    out["above_trend"] = (close > sma_trend).astype(float)

    return out


def generate_signals(df, trend_ma, breakout_len, trail_atr, max_hold):
    close = df["close"]
    n = len(df)

    ind = indicators(df, trend_ma, breakout_len, trail_atr, max_hold)
    sma_trend = ind["sma_trend"]
    is_breakout_close = ind["is_breakout_close"].astype(bool)
    atr = ind["atr"]

    above_trend = close > sma_trend

    raw_entry_signal = (above_trend & is_breakout_close).to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    running_max_close = -np.inf

    for i in range(n):
        if not in_position:
            if raw_entry_signal[i] and not np.isnan(close_arr[i]):
                entries[i] = True
                in_position = True
                entry_idx = i
                running_max_close = close_arr[i]
            continue

        # currently in position: update trailing reference including this bar
        if close_arr[i] > running_max_close:
            running_max_close = close_arr[i]

        bars_held = i - entry_idx
        cur_atr = atr_arr[i]

        trail_triggered = False
        if not np.isnan(cur_atr):
            trail_level = running_max_close - trail_atr * cur_atr
            if close_arr[i] < trail_level:
                trail_triggered = True

        hold_triggered = bars_held >= max_hold

        if trail_triggered or hold_triggered:
            exits[i] = True
            in_position = False
            entry_idx = -1
            running_max_close = -np.inf

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits