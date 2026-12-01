import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (17, 23, "int"),
    "hora_salida": (4, 10, "int"),
    "ma_n": (8, 35, "int"),
    "hold_bars": (3, 15, "int"),
}


def indicators(df, hora_entrada, hora_salida, ma_n, hold_bars):
    sma = df["close"].rolling(window=ma_n, min_periods=ma_n).mean()
    trend_diff = df["close"] - sma
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "sma": sma,
            "trend_diff": trend_diff,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, hora_salida, ma_n, hold_bars):
    sma = df["close"].rolling(window=ma_n, min_periods=ma_n).mean()
    trend_ok = (df["close"] > sma).to_numpy()
    hours = np.asarray(df.index.hour)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if hours[i] == hora_entrada and trend_ok[i]:
                entries.iat[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if hours[i] == hora_salida or bars_held >= hold_bars:
                exits.iat[i] = True
                in_position = False

    return entries, exits