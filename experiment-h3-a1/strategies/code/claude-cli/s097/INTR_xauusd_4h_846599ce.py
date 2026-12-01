import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "trend_n": (10, 100, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, dia_entrada, trend_n, hold_bars):
    trend_ma = df["close"].rolling(window=trend_n, min_periods=trend_n).mean()
    above_trend = (df["close"] > trend_ma).astype(int)
    weekday = pd.Series(df.index.dayofweek, index=df.index)
    is_target_day = (weekday == dia_entrada).astype(int)

    out = pd.DataFrame(index=df.index)
    out["trend_ma"] = trend_ma
    out["above_trend"] = above_trend
    out["is_target_day"] = is_target_day
    return out


def generate_signals(df, dia_entrada, trend_n, hold_bars):
    close = df["close"]
    trend_ma = close.rolling(window=trend_n, min_periods=trend_n).mean()

    weekday = pd.Series(df.index.dayofweek, index=df.index)
    is_first_bar_of_day = weekday.ne(weekday.shift(1))
    is_target_day = weekday == dia_entrada

    above_trend = close > trend_ma
    below_trend = close < trend_ma

    entry_signal = is_target_day & is_first_bar_of_day & above_trend

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entry_vals = entry_signal.values
    below_vals = below_trend.values
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            regime_break = below_vals[i]
            time_exit = bars_in_trade >= hold_bars
            if regime_break or time_exit:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits