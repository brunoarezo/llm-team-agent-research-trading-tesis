import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "max_barras": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(ventana, min_periods=ventana).mean()
    desviacion = log_ratio.rolling(ventana, min_periods=ventana).std(ddof=0)
    desviacion_segura = desviacion.replace(0, np.nan)
    z_score = (log_ratio - media) / desviacion_segura

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "desviacion": desviacion,
            "z_score": z_score,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras)
    idx = ind.index
    z_vals = ind["z_score"].values
    n = len(z_vals)

    z_prev = np.empty(n)
    z_prev[0] = np.nan
    z_prev[1:] = z_vals[:-1]

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for t in range(n):
        zt = z_vals[t]
        zt_prev = z_prev[t]
        if np.isnan(zt):
            continue

        if estado == 0:
            cruzo_abajo = (
                zt < -umbral_entrada
                and not np.isnan(zt_prev)
                and zt_prev >= -umbral_entrada
            )
            cruzo_arriba = (
                zt > umbral_entrada
                and not np.isnan(zt_prev)
                and zt_prev <= umbral_entrada
            )
            if cruzo_abajo:
                entradas_largo[t] = True
                estado = 1
                barras_en_pos = 0
            elif cruzo_arriba:
                entradas_corto[t] = True
                estado = -1
                barras_en_pos = 0

        elif estado == 1:
            barras_en_pos += 1
            if abs(zt) < umbral_salida or barras_en_pos >= max_barras:
                salidas_largo[t] = True
                estado = 0
                barras_en_pos = 0

        elif estado == -1:
            barras_en_pos += 1
            if abs(zt) < umbral_salida or barras_en_pos >= max_barras:
                salidas_corto[t] = True
                estado = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto