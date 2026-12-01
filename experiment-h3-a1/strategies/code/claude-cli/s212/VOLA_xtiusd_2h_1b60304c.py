import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (10, 40, "int"),
    "exp_mult": (1.3, 3.0, "float"),
    "ma_largo": (30, 120, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, vol_n, exp_mult, ma_largo, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rango = high - low

    # Media del rango de las vol_n barras PREVIAS a la actual (excluye la barra en curso)
    rango_prev = rango.shift(1)
    media_rango = rango_prev.rolling(window=vol_n, min_periods=vol_n).mean()

    # Ratio de expansión de la barra actual (ya cerrada en el momento de evaluar) vs su historia previa
    ratio_expansion = rango / media_rango

    # Posición del cierre dentro de su propio rango (0 = low, 1 = high)
    pos_cierre = (close - low) / rango.replace(0, np.nan)

    # Media móvil larga de estructura, evaluada sobre cierres pasados hasta la barra actual
    ma_larga = close.rolling(window=ma_largo, min_periods=ma_largo).mean()

    # Punto medio de cada barra (se usará como nivel objetivo de salida, desplazado en generate_signals)
    punto_medio = (high + low) / 2.0

    barra_bajista = (close < open_).astype(float)

    out = pd.DataFrame(
        {
            "rango": rango,
            "media_rango_prev": media_rango,
            "ratio_expansion": ratio_expansion,
            "pos_cierre": pos_cierre,
            "ma_larga": ma_larga,
            "punto_medio": punto_medio,
            "barra_bajista": barra_bajista,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_n, exp_mult, ma_largo, hold_max):
    ind = indicators(df, vol_n, exp_mult, ma_largo, hold_max)

    close = df["close"]

    condicion_expansion = ind["ratio_expansion"] > exp_mult
    condicion_bajista = ind["barra_bajista"] == 1.0
    condicion_tercio_inferior = ind["pos_cierre"] <= (1.0 / 3.0)
    condicion_estructura = close > ind["ma_larga"]

    disparo = (
        condicion_expansion
        & condicion_bajista
        & condicion_tercio_inferior
        & condicion_estructura
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    punto_medio_arr = ind["punto_medio"].to_numpy()
    close_arr = close.to_numpy()
    disparo_arr = disparo.to_numpy()

    en_posicion = False
    barras_en_posicion = 0
    nivel_salida = np.nan

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salir = False
            if not math.isnan(nivel_salida) and close_arr[i] >= nivel_salida:
                salir = True
            if barras_en_posicion >= hold_max:
                salir = True
            if salir:
                exits_arr[i] = True
                en_posicion = False
                nivel_salida = np.nan
                barras_en_posicion = 0
        else:
            if disparo_arr[i]:
                entries_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0
                nivel_salida = punto_medio_arr[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits