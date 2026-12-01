import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 150, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    # df_a = audusd, df_b = usdcad. usdcad va invertida respecto al dólar,
    # así que el spread de riesgo común se construye sumando los logs.
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a + log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sigma = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / sigma

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max)
    z = ind["z"]
    idx = z.index
    n = len(idx)

    # Series nuevas y propias (no vistas de arrays read-only de pandas/numpy).
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # Se lee z como numpy solo para consultar valores, nunca se escribe en él.
    z_vals = z.to_numpy(copy=True)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0
    z_prev = np.nan

    for i in range(n):
        z_t = z_vals[i]

        if np.isnan(z_t):
            z_prev = z_t
            continue

        if posicion == 0:
            if not np.isnan(z_prev):
                if z_t < -umbral_z and z_prev >= -umbral_z:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif z_t > umbral_z and z_prev <= umbral_z:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            debe_salir = (abs(z_t) < umbral_salida) or (barras_en_pos >= hold_max)
            if debe_salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        z_prev = z_t

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto