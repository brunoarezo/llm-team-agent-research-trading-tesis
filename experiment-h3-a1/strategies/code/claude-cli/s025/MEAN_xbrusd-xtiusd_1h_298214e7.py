import numpy as np
import pandas as pd

# Estrategia: reversion del spread Brent-WTI (log-ratio) durante la ventana
# horaria 18:00-22:00 UTC, en la que el flujo de cobertura fisica post-cierre
# de la sesion americana desalinea temporalmente el valor relativo entre las
# dos energias. Se opera "largo el spread" (compra xbrusd, vende xtiusd) o
# "corto el spread" (vende xbrusd, compra xtiusd) segun el z-score del
# log-ratio respecto a su media/desviacion movil de N barras.

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "barras_max": (4, 48, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, barras_max):
    idx = df_a.index
    log_ratio = np.log(df_a["close"]) - np.log(df_b["close"])

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = log_ratio.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    desviacion_segura = desviacion.replace(0.0, np.nan)
    z = (log_ratio - media) / desviacion_segura

    hora = pd.Series(idx.hour, index=idx)
    en_ventana = (hora >= 18) & (hora < 22)

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "desviacion": desviacion,
            "z": z,
            "en_ventana": en_ventana,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, barras_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, barras_max)
    z = ind["z"]
    en_ventana = ind["en_ventana"]
    idx = ind.index
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()
    ventana_vals = en_ventana.to_numpy()

    for i in range(n):
        z_i = z_vals[i]
        ventana_i = ventana_vals[i]

        if np.isnan(z_i):
            continue

        if estado == 0:
            if ventana_i and z_i < -umbral_entrada:
                entradas_largo[i] = True
                estado = 1
                barras_en_pos = 0
            elif ventana_i and z_i > umbral_entrada:
                entradas_corto[i] = True
                estado = -1
                barras_en_pos = 0

        elif estado == 1:
            barras_en_pos += 1
            if abs(z_i) < umbral_salida or barras_en_pos >= barras_max:
                salidas_largo[i] = True
                estado = 0
                barras_en_pos = 0

        elif estado == -1:
            barras_en_pos += 1
            if abs(z_i) < umbral_salida or barras_en_pos >= barras_max:
                salidas_corto[i] = True
                estado = 0
                barras_en_pos = 0

    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )