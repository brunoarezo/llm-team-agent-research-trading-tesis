import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_period": (5, 30, "int"),
    "slow_period": (20, 80, "int"),
    "slope_lookback": (3, 20, "int"),
    "tp_mult": (1.0, 4.0, "float"),
    "max_bars": (5, 60, "int"),
}


def indicators(df, fast_period, slow_period, slope_lookback, tp_mult, max_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    fast_ma = close.rolling(window=fast_period, min_periods=fast_period).mean()
    slow_ma = close.rolling(window=slow_period, min_periods=slow_period).mean()
    slow_slope = slow_ma - slow_ma.shift(slope_lookback)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    tp_level = fast_ma + tp_mult * atr

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["slow_slope"] = slow_slope
    out["atr"] = atr
    out["tp_level"] = tp_level
    return out


def generate_signals(df, fast_period, slow_period, slope_lookback, tp_mult, max_bars):
    ind = indicators(df, fast_period, slow_period, slope_lookback, tp_mult, max_bars)
    close = df["close"]
    open_ = df["open"]

    fast_ma = ind["fast_ma"]
    slow_ma = ind["slow_ma"]
    slow_slope = ind["slow_slope"]
    tp_level = ind["tp_level"]

    trend_up = (fast_ma > slow_ma) & (slow_slope > 0)
    pullback = (close < fast_ma) & (close >= slow_ma)
    bullish_turn = close > open_

    valid = fast_ma.notna() & slow_ma.notna() & slow_slope.notna() & tp_level.notna()
    raw_entry = trend_up & pullback & bullish_turn & valid

    cross_below_slow = (close < slow_ma) & (close.shift(1) >= slow_ma)
    take_profit = close > tp_level

    idx = df.index
    entry_arr = raw_entry.to_numpy()
    cross_arr = cross_below_slow.fillna(False).to_numpy()
    tp_arr = take_profit.fillna(False).to_numpy()

    entries_arr = np.zeros(len(idx), dtype=bool)
    exits_arr = np.zeros(len(idx), dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(len(idx)):
        if not in_position:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            exit_now = cross_arr[i] or tp_arr[i] or (bars_in_position >= max_bars)
            if exit_now:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)
    return entries, exits