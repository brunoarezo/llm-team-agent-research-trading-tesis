import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (40, 160, "int"),
    "umbral_entrada": (1.2, 3.0, "float"),
    "umbral_salida": (0.15, 0.8, "float"),
    "umbral_stop": (3.0, 5.5, "float"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    media = spread.ewm(span=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["umbral_entrada"] = umbral_entrada
    out["umbral_salida"] = umbral_salida
    out["umbral_stop"] = umbral_stop

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop)
    z = ind["z"]

    idx = df_a.index
    # Fin de sesion: cambio de dia respecto a la barra siguiente (ultima barra de cada dia)
    dias = pd.Series(idx.date, index=idx)
    fin_sesion = dias.ne(dias.shift(-1))
    fin_sesion = fin_sesion.fillna(True)

    z_valido = z.notna()

    entradas_largo = z_valido & (z < -umbral_entrada) & (z > -umbral_stop)
    entradas_corto = z_valido & (z > umbral_entrada) & (z < umbral_stop)

    salidas_por_reversion = z_valido & (z.abs() < umbral_salida)
    salidas_por_stop = z_valido & (z.abs() > umbral_stop)

    salidas_largo = salidas_por_reversion | salidas_por_stop | fin_sesion
    salidas_corto = salidas_por_reversion | salidas_por_stop | fin_sesion

    # Sin datos suficientes de z, no se puede evaluar: no hay entrada ni salida forzada por z
    salidas_largo = salidas_largo & (z_valido | fin_sesion)
    salidas_corto = salidas_corto & (z_valido | fin_sesion)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    # Exclusividad estricta entre las cuatro series
    entradas_corto = entradas_corto & ~entradas_largo

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto