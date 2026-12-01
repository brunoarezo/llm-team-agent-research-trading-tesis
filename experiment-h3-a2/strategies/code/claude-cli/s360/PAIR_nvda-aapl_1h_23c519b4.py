import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 150, "int"),
    "vol_max_mult": (1.5, 6.0, "float"),
}


def _log_ratio_comun(df_a, df_b):
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]
    log_ratio = np.log(close_a) - np.log(close_b)
    return idx, log_ratio


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, vol_max_mult):
    idx, log_ratio = _log_ratio_comun(df_a, df_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = log_ratio.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    desviacion_segura = desviacion.replace(0.0, np.nan)

    z = (log_ratio - media) / desviacion_segura

    maximo = log_ratio.rolling(window=ventana, min_periods=ventana).max()
    minimo = log_ratio.rolling(window=ventana, min_periods=ventana).min()
    rango_norm = (maximo - minimo) / desviacion_segura

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "desviacion": desviacion,
            "z": z,
            "rango_norm": rango_norm,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, vol_max_mult):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, vol_max_mult)
    idx = ind.index
    z_vals = ind["z"].to_numpy()
    rango_vals = ind["rango_norm"].to_numpy()
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    estado = 0  # 0 = plano, 1 = largo del spread, -1 = corto del spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        ri = rango_vals[i]
        valido = not (math.isnan(zi) or math.isnan(ri))

        if estado == 0:
            if valido and ri <= vol_max_mult:
                if zi < -umbral_entrada:
                    entradas_largo[i] = True
                    estado = 1
                    barras_en_posicion = 0
                elif zi > umbral_entrada:
                    entradas_corto[i] = True
                    estado = -1
                    barras_en_posicion = 0

        elif estado == 1:
            barras_en_posicion += 1
            salir = (valido and zi >= -umbral_salida) or barras_en_posicion >= hold_max
            if salir:
                salidas_largo[i] = True
                estado = 0
                barras_en_posicion = 0

        elif estado == -1:
            barras_en_posicion += 1
            salir = (valido and zi <= umbral_salida) or barras_en_posicion >= hold_max
            if salir:
                salidas_corto[i] = True
                estado = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto