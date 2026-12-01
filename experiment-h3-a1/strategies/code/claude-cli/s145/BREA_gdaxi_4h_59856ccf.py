import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (15, 60, "int"),
    "n_trend": (50, 200, "int"),
    "n_salida": (5, 40, "int"),
    "max_bars": (10, 80, "int"),
}


def indicators(df, n_canal, n_trend, n_salida, max_bars):
    close = df["close"]

    donchian_high = close.rolling(window=n_canal).max().shift(1)
    donchian_low = close.rolling(window=n_salida).min().shift(1)
    sma_trend = close.rolling(window=n_trend).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["sma_trend"] = sma_trend
    out["close"] = close

    return out


def generate_signals(df, n_canal, n_trend, n_salida, max_bars):
    close = df["close"]

    donchian_high = close.rolling(window=n_canal).max().shift(1)
    donchian_low = close.rolling(window=n_salida).min().shift(1)
    sma_trend = close.rolling(window=n_trend).mean()

    entries = (close > donchian_high) & (close > sma_trend)
    entries = entries.fillna(False)

    exit_low = (close < donchian_low).fillna(False)

    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    exit_low_arr = exit_low.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_in_trade += 1
            if exit_low_arr[i] or bars_in_trade >= max_bars:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits