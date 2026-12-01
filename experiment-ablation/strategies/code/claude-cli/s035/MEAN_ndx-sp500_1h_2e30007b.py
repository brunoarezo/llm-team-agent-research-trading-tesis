import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (60, 200, "int"),
    "umbral_entrada": (1.2, 3.0, "float"),
    "umbral_salida": (0.1, 0.8, "float"),
    "max_barras": (10, 60, "int"),
    "umbral_emergencia": (3.0, 5.5, "float"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, umbral_emergencia):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].loc[idx]
    close_b = df_b["close"].loc[idx]

    ratio = close_a / close_b
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (ratio - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    fechas = pd.Series(idx.date, index=idx)
    primera_barra_dia = fechas.ne(fechas.shift(1))

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "media_ratio": media,
            "desv_ratio": desv,
            "z": z,
            "primera_barra_dia": primera_barra_dia,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, umbral_emergencia):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, umbral_emergencia)
    idx = ind.index

    z = ind["z"].to_numpy()
    barra_valida_entrada = (~ind["primera_barra_dia"]).to_numpy()

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z[i]
        if math.isnan(zi):
            continue

        if estado == 0:
            if not barra_valida_entrada[i]:
                continue
            if zi < -umbral_entrada:
                entradas_largo[i] = True
                estado = 1
                barras_en_posicion = 0
            elif zi > umbral_entrada:
                entradas_corto[i] = True
                estado = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            debe_salir = (
                abs(zi) < umbral_salida
                or barras_en_posicion >= max_barras
                or abs(zi) > umbral_emergencia
            )
            if debe_salir:
                if estado == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                estado = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto