import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (0, 6, "int"),
    "hora_salida": (6, 14, "int"),
    "umbral_ret": (0.1, 1.5, "float"),
    "atr_n": (5, 30, "int"),
    "hold_max": (4, 20, "int"),
}


def indicators(df, hora_entrada, hora_salida, umbral_ret, atr_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # ATR clásico, calculado solo con barras hasta la actual (incluida) -> sin fuga.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Cierre del día hábil anterior, sin usar ninguna barra del día actual.
    # 1) se agrega por día el ÚLTIMO cierre observado ese día (dato ya cerrado
    #    una vez terminado ese día calendario/hábil).
    # 2) se desplaza esa serie diaria un día hacia adelante (shift(1)), de modo
    #    que el valor asignado al día D proviene exclusivamente de datos del
    #    día D-1, jamás del propio día D.
    # 3) se propaga ese valor a cada barra intradía del día D mediante un mapeo
    #    por etiqueta de día (no por posición), así ninguna barra del día D
    #    puede "ver" su propio cierre final.
    day = pd.Series(df.index.normalize(), index=df.index)
    daily_last_close = close.groupby(day).last()
    prev_day_close_daily = daily_last_close.shift(1)
    prev_day_close = day.map(prev_day_close_daily)

    disc = prev_day_close - close
    ret_desc = disc / atr

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "atr": atr,
            "prev_day_close": prev_day_close,
            "ret_desc": ret_desc,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, hora_salida, umbral_ret, atr_n, hold_max):
    ind = indicators(df, hora_entrada, hora_salida, umbral_ret, atr_n, hold_max)
    ret_desc = ind["ret_desc"].values
    hour = ind["hour"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if hour[i] == hora_salida or bars_in_pos >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
            continue

        if hour[i] == hora_entrada and not np.isnan(ret_desc[i]) and ret_desc[i] > umbral_ret:
            entries[i] = True
            in_position = True
            bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits