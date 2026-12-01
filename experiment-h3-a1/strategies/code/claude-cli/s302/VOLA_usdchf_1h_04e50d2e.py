import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_win": (10, 60, "int"),
    "k_exp": (1.2, 3.0, "float"),
    "trend_win": (20, 100, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, vol_win, k_exp, trend_win, hold_max):
    rango = df["high"] - df["low"]
    rango_med = rango.shift(1).rolling(window=vol_win, min_periods=vol_win).mean()

    rango_ratio = rango / rango_med

    rango_seguro = rango.replace(0, np.nan)
    close_pos = (df["close"] - df["low"]) / rango_seguro

    close_ma_trend = df["close"].rolling(window=trend_win, min_periods=trend_win).mean()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_med"] = rango_med
    out["rango_ratio"] = rango_ratio
    out["close_pos"] = close_pos
    out["close_ma_trend"] = close_ma_trend
    return out


def generate_signals(df, vol_win, k_exp, trend_win, hold_max):
    ind = indicators(df, vol_win, k_exp, trend_win, hold_max)

    rango = ind["rango"]
    rango_med = ind["rango_med"]
    close_pos = ind["close_pos"]
    close_ma_trend = ind["close_ma_trend"]

    cond_expansion = rango > (k_exp * rango_med)
    cond_bajista_barra = df["close"] < df["open"]
    cond_cierre_extremo = close_pos < (1.0 / 3.0)
    cond_filtro_tendencia = df["close"] > close_ma_trend

    entradas = (
        cond_expansion
        & cond_bajista_barra
        & cond_cierre_extremo
        & cond_filtro_tendencia
    ).fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entradas_arr = entradas.to_numpy()
    rango_arr = rango.to_numpy()
    rango_med_arr = rango_med.to_numpy()

    salidas_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            normalizado = (
                not np.isnan(rango_arr[i])
                and not np.isnan(rango_med_arr[i])
                and rango_arr[i] < rango_med_arr[i]
            )
            tiempo_agotado = barras_en_posicion >= hold_max

            if normalizado or tiempo_agotado:
                salidas_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                continue

        if (not en_posicion) and entradas_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas