import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_high": (40, 240, "int"),
    "n_exit": (15, 60, "int"),
    "trend_len": (50, 300, "int"),
    "max_hold": (60, 360, "int"),
}


def indicators(df, n_high, n_exit, trend_len, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal superior: máximo más alto de las n_high barras ANTERIORES
    # (excluye la barra actual mediante shift(1))
    upper_channel = high.shift(1).rolling(window=n_high, min_periods=n_high).max()

    # Canal inferior de salida (tortuga): mínimo más bajo de las n_exit barras ANTERIORES
    lower_channel_exit = low.shift(1).rolling(window=n_exit, min_periods=n_exit).min()

    # Media de tendencia de fondo
    trend_sma = close.rolling(window=trend_len, min_periods=trend_len).mean()

    out = pd.DataFrame(index=df.index)
    out["upper_channel"] = upper_channel
    out["lower_channel_exit"] = lower_channel_exit
    out["trend_sma"] = trend_sma
    out["close"] = close
    out["max_hold"] = max_hold
    return out


def generate_signals(df, n_high, n_exit, trend_len, max_hold):
    ind = indicators(df, n_high, n_exit, trend_len, max_hold)

    close = df["close"]
    upper_channel = ind["upper_channel"]
    lower_channel_exit = ind["lower_channel_exit"]
    trend_sma = ind["trend_sma"]

    breakout = close > upper_channel
    above_trend = close > trend_sma

    raw_entry = breakout & above_trend
    raw_exit_channel = close < lower_channel_exit

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    valid = raw_entry.values
    exit_signal = raw_exit_channel.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if valid[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exit_signal[i] or bars_in_position >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits