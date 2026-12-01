import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_mult": (1.3, 4.0, "float"),
    "rango_mult": (1.0, 3.0, "float"),
    "cierre_extremo": (0.05, 0.30, "float"),
    "n_barras_salida": (3, 15, "int"),
    "stop_mult": (0.2, 1.2, "float"),
}


def _prev_session_median_ticks(df):
    # Mediana del volumen de tics de la sesion previa completamente cerrada
    # (dia natural anterior), materializada antes de usarse (sin lookahead).
    fecha = df.index.normalize()
    dias = pd.Series(fecha, index=df.index)
    # mediana de volumen por dia natural
    mediana_por_dia = df.groupby(dias)["volume"].median()
    # para cada barra, la mediana correspondiente es la del dia natural ANTERIOR
    # (shift(1) sobre la serie de dias ya ordenada, sin usar datos del dia en curso)
    mediana_por_dia_shift = mediana_por_dia.shift(1)
    # mapeo dia -> mediana previa, reindexado a cada barra
    m_prev = dias.map(mediana_por_dia_shift)
    return m_prev


def indicators(df, vol_mult, rango_mult, cierre_extremo, n_barras_salida, stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    rango_barra = high - low
    ret_barra = close - open_

    m_prev_sesion = _prev_session_median_ticks(df)

    mediana_rango_100 = rango_barra.rolling(window=100, min_periods=100).median()

    rango_seguro = rango_barra.replace(0, np.nan)
    pos_cierre_en_rango = (close - low) / rango_seguro

    ratio_volumen = volume / m_prev_sesion.replace(0, np.nan)
    ratio_rango = rango_barra / mediana_rango_100.replace(0, np.nan)

    punto_medio_barra = (high + low) / 2.0
    nivel_stop = low - stop_mult * rango_barra

    out = pd.DataFrame(index=df.index)
    out["m_prev_sesion"] = m_prev_sesion
    out["mediana_rango_100"] = mediana_rango_100
    out["rango_barra"] = rango_barra
    out["ret_barra"] = ret_barra
    out["pos_cierre_en_rango"] = pos_cierre_en_rango
    out["ratio_volumen"] = ratio_volumen
    out["ratio_rango"] = ratio_rango
    out["punto_medio_barra"] = punto_medio_barra
    out["nivel_stop"] = nivel_stop
    return out


def generate_signals(df, vol_mult, rango_mult, cierre_extremo, n_barras_salida, stop_mult):
    ind = indicators(df, vol_mult, rango_mult, cierre_extremo, n_barras_salida, stop_mult)
    close = df["close"]
    low = df["low"]

    cond_volumen = ind["ratio_volumen"] > vol_mult
    cond_retorno_negativo = ind["ret_barra"] < 0
    cond_rango_amplio = ind["ratio_rango"] > rango_mult
    cond_cierre_extremo = ind["pos_cierre_en_rango"] < cierre_extremo

    entradas = (
        cond_volumen
        & cond_retorno_negativo
        & cond_rango_amplio
        & cond_cierre_extremo
    ).fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    punto_medio_arr = ind["punto_medio_barra"].to_numpy()
    nivel_stop_arr = ind["nivel_stop"].to_numpy()
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    entradas_arr = entradas.to_numpy()

    en_posicion = False
    barras_en_posicion = 0
    objetivo_medio = np.nan
    nivel_stop_actual = np.nan

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salida_por_objetivo = close_arr[i] > objetivo_medio
            salida_por_stop = low_arr[i] < nivel_stop_actual
            salida_por_tiempo = barras_en_posicion >= n_barras_salida
            if salida_por_objetivo or salida_por_stop or salida_por_tiempo:
                salidas.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
                objetivo_medio = np.nan
                nivel_stop_actual = np.nan
            continue

        if entradas_arr[i]:
            en_posicion = True
            barras_en_posicion = 0
            objetivo_medio = punto_medio_arr[i]
            nivel_stop_actual = nivel_stop_arr[i]

    return entradas, salidas