import pandas as pd
import numpy as np

PARAM_SPACE = {
    "look_n": (10, 60, "int"),
    "atr_n": (7, 30, "int"),
    "pull_mult": (0.8, 3.0, "float"),
    "trend_ma": (30, 150, "int"),
    "exit_ma": (5, 30, "int"),
}


def indicators(df, look_n, atr_n, pull_mult, trend_ma, exit_ma):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    rolling_high = high.rolling(look_n, min_periods=look_n).max().shift(1)
    rolling_low = low.rolling(look_n, min_periods=look_n).min().shift(1)

    pullback_dist = rolling_high - close
    pullback_atr = pullback_dist / atr

    trend_ma_series = close.rolling(trend_ma, min_periods=trend_ma).mean()
    trend_ma_ref = trend_ma_series.shift(trend_ma)
    trend_up = trend_ma_series > trend_ma_ref

    exit_ma_series = close.rolling(exit_ma, min_periods=exit_ma).mean()

    bullish_bar = close > open_

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rolling_high"] = rolling_high
    out["rolling_low"] = rolling_low
    out["pullback_atr"] = pullback_atr
    out["trend_ma"] = trend_ma_series
    out["trend_ma_ref"] = trend_ma_ref
    out["trend_up"] = trend_up.astype(float)
    out["exit_ma"] = exit_ma_series
    out["bullish_bar"] = bullish_bar.astype(float)
    return out


def generate_signals(df, look_n, atr_n, pull_mult, trend_ma, exit_ma):
    close = df["close"]
    ind = indicators(df, look_n, atr_n, pull_mult, trend_ma, exit_ma)

    valid = ind["atr"].notna() & ind["rolling_high"].notna() & ind["rolling_low"].notna() & ind["trend_ma_ref"].notna() & ind["exit_ma"].notna()

    pullback_condition = ind["pullback_atr"] >= pull_mult
    trend_condition = ind["trend_up"] > 0
    bullish_condition = ind["bullish_bar"] > 0

    entries = valid & pullback_condition & trend_condition & bullish_condition
    entries = entries.fillna(False)

    exit_ma_recover = close >= ind["exit_ma"]
    invalidation = close < ind["rolling_low"]

    exits_signal = (exit_ma_recover | invalidation) & valid
    exits_signal = exits_signal.fillna(False)

    max_hold = look_n

    entries_arr = entries.to_numpy()
    exits_signal_arr = exits_signal.to_numpy()
    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if exits_signal_arr[i] or bars_in_pos >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
        elif entries_arr[i]:
            in_position = True
            bars_in_pos = 0

    entries_out = pd.Series(entries_arr, index=df.index)
    exits_out = pd.Series(exits_arr, index=df.index)

    return entries_out, exits_out