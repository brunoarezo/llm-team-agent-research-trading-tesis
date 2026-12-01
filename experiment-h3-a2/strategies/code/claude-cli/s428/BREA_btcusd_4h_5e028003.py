import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_barras": (10, 80, "int"),
    "cierres_confirmacion": (1, 5, "int"),
    "posicion_cierre_min": (0.3, 0.9, "float"),
    "salida_barras": (5, 30, "int"),
    "hold_max": (8, 60, "int"),
}


def indicators(df, canal_barras, cierres_confirmacion, posicion_cierre_min,
               salida_barras, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Canal superior de cierres: máximo de los cierres de las N barras
    # previas, excluyendo la barra actual (shift(1) evita lookahead).
    cc_n = close.shift(1).rolling(window=canal_barras, min_periods=canal_barras).max()

    # Canal inferior de cierres (simétrico) para la salida.
    cl_n = close.shift(1).rolling(window=salida_barras, min_periods=salida_barras).min()

    # Posición del cierre dentro del rango de la propia barra.
    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango

    # Barra por encima de su propio canal de cierres.
    por_encima = (close > cc_n).astype(float)
    por_encima[cc_n.isna()] = np.nan

    # Persistencia: cuántas de las últimas cierres_confirmacion barras
    # (incluida la actual) estuvieron por encima de su canal.
    persistencia_count = por_encima.rolling(window=cierres_confirmacion,
                                             min_periods=cierres_confirmacion).sum()

    out = pd.DataFrame(index=df.index)
    out["cc_n"] = cc_n
    out["cl_n"] = cl_n
    out["pos_en_rango"] = pos_en_rango
    out["por_encima"] = por_encima
    out["persistencia_count"] = persistencia_count
    return out


def generate_signals(df, canal_barras, cierres_confirmacion, posicion_cierre_min,
                      salida_barras, hold_max):
    ind = indicators(df, canal_barras, cierres_confirmacion, posicion_cierre_min,
                      salida_barras, hold_max)

    close = df["close"].to_numpy()
    cl_n = ind["cl_n"].to_numpy()
    persistencia_count = ind["persistencia_count"].to_numpy()
    pos_en_rango = ind["pos_en_rango"].to_numpy()

    n = len(df)
    señal_entrada_cruda = (
        (persistencia_count == cierres_confirmacion)
        & (pos_en_rango >= posicion_cierre_min)
    )
    señal_entrada_cruda = np.where(np.isnan(señal_entrada_cruda.astype(float)), False,
                                    señal_entrada_cruda)

    entradas = np.zeros(n, dtype=bool)
    salidas = np.zeros(n, dtype=bool)

    en_posicion = False
    barra_entrada = -1

    for i in range(n):
        if en_posicion:
            barras_en_posicion = i - barra_entrada
            cl_valido = not np.isnan(cl_n[i])
            condicion_canal = cl_valido and (close[i] < cl_n[i])
            condicion_tiempo = barras_en_posicion >= hold_max
            if condicion_canal or condicion_tiempo:
                salidas[i] = True
                en_posicion = False
                barra_entrada = -1
        else:
            if bool(señal_entrada_cruda[i]):
                entradas[i] = True
                en_posicion = True
                barra_entrada = i

    entradas = pd.Series(entradas, index=df.index)
    salidas = pd.Series(salidas, index=df.index)
    return entradas, salidas