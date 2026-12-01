import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (10, 60, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "hold_max": (4, 24, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def _london_session_mask(index):
    # Sesión de Londres aproximada en hora UTC del índice: 07:00-16:00.
    horas = index.hour
    return (horas >= 7) & (horas <= 16)


def indicators(df, z_n, z_entrada, z_salida, hold_max, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    media = close.rolling(z_n, min_periods=z_n).mean()
    desv = close.rolling(z_n, min_periods=z_n).std(ddof=0)
    z = (close - media) / desv.replace(0.0, np.nan)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    es_londres = pd.Series(_london_session_mask(df.index), index=df.index)

    out = pd.DataFrame(
        {
            "close": close,
            "media": media,
            "desv": desv,
            "z": z,
            "atr": atr,
            "es_londres": es_londres,
        },
        index=df.index,
    )
    return out


def generate_signals(df, z_n, z_entrada, z_salida, hold_max, stop_atr):
    ind = indicators(df, z_n, z_entrada, z_salida, hold_max, stop_atr)
    close = df["close"]
    z = ind["z"]
    atr = ind["atr"]
    es_londres = ind["es_londres"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    valid = z.notna() & atr.notna()

    en_posicion = False
    barras_en_posicion = 0
    precio_entrada = np.nan
    nivel_stop = np.nan

    z_vals = z.values
    atr_vals = atr.values
    close_vals = close.values
    low_vals = df["low"].values
    londres_vals = es_londres.values
    valid_vals = valid.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if valid_vals[i] and londres_vals[i] and z_vals[i] < -z_entrada:
                en_posicion = True
                barras_en_posicion = 0
                precio_entrada = close_vals[i]
                nivel_stop = precio_entrada - stop_atr * atr_vals[i]
                entries_arr[i] = True
        else:
            barras_en_posicion += 1
            salida = False

            if low_vals[i] <= nivel_stop:
                salida = True
            elif valid_vals[i] and z_vals[i] > -z_salida:
                salida = True
            elif barras_en_posicion >= hold_max:
                salida = True

            if salida:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                precio_entrada = np.nan
                nivel_stop = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits