import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (10, 60, "int"),
    "ma_slow": (60, 220, "int"),
    "pull_n": (2, 12, "int"),
    "stop_atr": (1.5, 6.0, "float"),
}


def indicators(df, ma_fast, ma_slow, pull_n, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    fast_ma = close.rolling(ma_fast).mean()
    slow_ma = close.rolling(ma_slow).mean()

    trend_state = (fast_ma > slow_ma).astype(float)

    close_pull = close.shift(pull_n)
    pullback = close < close_pull

    above_slow = close > slow_ma

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["trend_state"] = trend_state
    out["pullback"] = pullback.astype(float)
    out["above_slow"] = above_slow.astype(float)
    out["atr"] = atr
    out["stop_level_ref"] = close - stop_atr * atr
    return out


def generate_signals(df, ma_fast, ma_slow, pull_n, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    fast_ma = close.rolling(ma_fast).mean()
    slow_ma = close.rolling(ma_slow).mean()

    bullish_state = fast_ma > slow_ma

    close_pull = close.shift(pull_n)
    pullback = close < close_pull

    above_slow = close > slow_ma

    entries = bullish_state & pullback & above_slow
    entries = entries.fillna(False)

    trend_end = fast_ma < slow_ma

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_close = np.nan

    close_vals = close.to_numpy()
    trend_end_vals = trend_end.to_numpy()
    atr_vals = atr.to_numpy()
    entries_vals = entries.to_numpy()
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            stop_level = entry_close - stop_atr * atr_vals[i]
            hit_trend_end = bool(trend_end_vals[i]) if not np.isnan(trend_end_vals[i]) else False
            hit_stop = (close_vals[i] < stop_level) if not np.isnan(stop_level) else False
            if hit_trend_end or hit_stop:
                exits_vals[i] = True
                in_position = False
                entry_close = np.nan
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_close = close_vals[i]

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits