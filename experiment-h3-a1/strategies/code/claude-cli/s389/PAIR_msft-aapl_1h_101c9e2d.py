import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _spread_zscore(df_a, df_b, ventana_z):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_ratio = np.log(close_a / close_b)
    media = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desv = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).std()

    z = (log_ratio - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    return idx, log_ratio, media, desv, z


def indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max):
    idx, log_ratio, media, desv, z = _spread_zscore(df_a, df_b, ventana_z)

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio
    out["media_log_ratio"] = media
    out["desv_log_ratio"] = desv
    out["z_score"] = z
    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max):
    idx, log_ratio, media, desv, z = _spread_zscore(df_a, df_b, ventana_z)
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zv = z_vals[i]

        if np.isnan(zv):
            if posicion != 0:
                barras_en_pos += 1
            continue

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