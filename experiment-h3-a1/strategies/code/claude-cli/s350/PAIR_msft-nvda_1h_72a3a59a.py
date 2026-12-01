import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 120, "int"),
}


def _log_ratio_zscore(df_a, df_b, ventana_z):
    close_a = df_a["close"]
    close_b = df_b["close"]
    log_ratio = np.log(close_a / close_b)
    delta = log_ratio.diff()
    media = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).mean()
    sigma_delta = delta.rolling(window=ventana_z, min_periods=ventana_z).std()
    sigma = sigma_delta * np.sqrt(ventana_z)
    z = (log_ratio - media) / sigma.replace(0.0, np.nan)
    return log_ratio, media, sigma, z


def indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max):
    log_ratio, media, sigma, z = _log_ratio_zscore(df_a, df_b, ventana_z)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media_log_ratio"] = media
    out["sigma_escalada"] = sigma
    out["zscore"] = z
    out["umbral_z"] = umbral_z
    out["umbral_salida"] = umbral_salida
    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max):
    _, _, _, z = _log_ratio_zscore(df_a, df_b, ventana_z)
    z = z.fillna(0.0)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values

    for i in range(n):
        zv = z_vals[i]

        if posicion == 0:
            if zv < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zv > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zv) < umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zv) < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto