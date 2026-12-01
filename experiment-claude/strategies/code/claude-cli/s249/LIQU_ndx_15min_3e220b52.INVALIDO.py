import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k": (0.3, 3.0, "float"),
    "hold_max": (2, 30, "int"),
    "hora_ini": (8, 15, "int"),
    "pos_tercio": (0.4, 0.9, "float"),
}


def indicators(df, atr_n, k, hold_max, hora_ini, pos_tercio):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    close_1 = close.shift(1)
    close_2 = close.shift(2)
    close_3 = close.shift(3)

    down1 = close < close_1
    down2 = close_1 < close_2
    down3 = close_2 < close_3
    three_down = down1 & down2 & down3

    ret3 = (close - close_3) / atr

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    hora = pd.Series(df.index.hour, index=df.index)
    sesion = (hora >= hora_ini) & (hora < hora_ini + 6)

    out = pd.DataFrame(
        {
            "atr": atr,
            "ret3_over_atr": ret3,
            "close_pos": close_pos,
            "three_down": three_down.astype(float),
            "sesion": sesion.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, k, hold_max, hora_ini, pos_tercio):
    ind = indicators(df, atr_n, k, hold_max, hora_ini, pos_tercio)

    entry_cond = (
        (ind["three_down"] > 0)
        & (ind["ret3_over_atr"] < -k)
        & (ind["close_pos"] > pos_tercio)
        & (ind["sesion"] > 0)
    )
    entry_cond = entry_cond.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entry_high = np.nan

    close = df["close"]
    high = df["high"]

    idx = df.index
    entry_arr = entry_cond.to_numpy()
    close_arr = close.to_numpy()
    high_arr = high.to_numpy()

    entries_arr = np.zeros(len(idx), dtype=bool)
    exits_arr = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        if not in_position:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
                entry_high = high_arr[i]
        else:
            bars_held += 1
            if close_arr[i] > entry_high or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                entry_high = np.nan
                bars_held = 0

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)

    return entries, exits