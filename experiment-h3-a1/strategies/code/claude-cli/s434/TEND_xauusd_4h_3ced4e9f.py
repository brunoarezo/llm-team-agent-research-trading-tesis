import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "channel_len": (10, 80, "int"),
    "break_atr": (0.0, 1.0, "float"),
    "atr_len": (10, 100, "int"),
    "exit_len": (5, 40, "int"),
    "max_hold": (20, 150, "int"),
}


def _atr(high, low, close, length):
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=length, min_periods=length).mean()


def indicators(df, channel_len, break_atr, atr_len, exit_len, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal superior calculado sin la barra en curso: máximo de las
    # channel_len barras anteriores (excluye la actual vía shift(1)).
    upper_channel = high.shift(1).rolling(window=channel_len, min_periods=channel_len).max()
    # Canal inferior de salida, también sin la barra en curso.
    lower_channel = low.shift(1).rolling(window=exit_len, min_periods=exit_len).min()

    atr = _atr(high, low, close, atr_len)

    breakout_margin = close - (upper_channel + break_atr * atr)

    out = pd.DataFrame(
        {
            "upper_channel": upper_channel,
            "lower_channel": lower_channel,
            "atr": atr,
            "breakout_margin": breakout_margin,
        },
        index=df.index,
    )
    return out


def generate_signals(df, channel_len, break_atr, atr_len, exit_len, max_hold):
    ind = indicators(df, channel_len, break_atr, atr_len, exit_len, max_hold)
    close = df["close"]

    valid = ind["upper_channel"].notna() & ind["atr"].notna()
    entries = (ind["breakout_margin"] > 0) & valid
    entries = entries.fillna(False)

    exit_signal = (close < ind["lower_channel"]) & ind["lower_channel"].notna()
    exit_signal = exit_signal.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    exit_signal_arr = exit_signal.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_signal_arr[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits