import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.5, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "min_disp": (0.05, 2.0, "float"),
    "max_hold": (6, 60, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    idx = close_a.index.union(close_b.index).sort_values()
    a = close_a.reindex(idx).ffill()
    b = close_b.reindex(idx).ffill()

    spread = (a - b).rename("spread")

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    disp = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    # Solo datos ya cerrados hasta la barra anterior: desplazamos un paso.
    media_prev = media.shift(1)
    disp_prev = disp.shift(1)

    z = (spread - media_prev) / disp_prev
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media_prev,
            "desviacion": disp_prev,
            "z_score": z,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, min_disp, max_hold):
    return _spread_zscore(df_a, df_b, ventana)


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, min_disp, max_hold):
    ind = _spread_zscore(df_a, df_b, ventana)
    idx = ind.index

    z = ind["z_score"]
    disp = ind["desviacion"]

    valido = z.notna() & disp.notna()
    disp_suficiente = disp > min_disp

    entradas_largo_raw = valido & disp_suficiente & (z < -umbral_entrada)
    entradas_corto_raw = valido & disp_suficiente & (z > umbral_entrada)

    z_abs = z.abs()
    salida_por_zscore = z.notna() & (z_abs < umbral_salida)

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    entradas_largo_raw_vals = entradas_largo_raw.to_numpy()
    entradas_corto_raw_vals = entradas_corto_raw.to_numpy()
    salida_por_zscore_vals = salida_por_zscore.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        if posicion == 0:
            if entradas_largo_raw_vals[i]:
                posicion = 1
                barras_en_posicion = 0
                entradas_largo[i] = True
            elif entradas_corto_raw_vals[i]:
                posicion = -1
                barras_en_posicion = 0
                entradas_corto[i] = True
        else:
            barras_en_posicion += 1
            debe_salir = salida_por_zscore_vals[i] or (barras_en_posicion >= max_hold)
            if debe_salir:
                if posicion == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo_s = pd.Series(entradas_largo, index=idx)
    salidas_largo_s = pd.Series(salidas_largo, index=idx)
    entradas_corto_s = pd.Series(entradas_corto, index=idx)
    salidas_corto_s = pd.Series(salidas_corto, index=idx)

    return entradas_largo_s, salidas_largo_s, entradas_corto_s, salidas_corto_s