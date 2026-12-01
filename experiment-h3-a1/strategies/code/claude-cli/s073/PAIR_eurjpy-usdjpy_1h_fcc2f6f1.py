import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "vol_min": (0.0005, 0.01, "float"),
    "hold_max": (10, 200, "int"),
}


def _zscore_components(df_a, df_b, ventana):
    log_ratio = np.log(df_a["close"]) - np.log(df_b["close"])
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    sigma = log_ratio.rolling(window=ventana, min_periods=ventana).std()
    zscore = (log_ratio - media) / sigma.replace(0.0, np.nan)
    return log_ratio, media, sigma, zscore


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, vol_min, hold_max):
    log_ratio, media, sigma, zscore = _zscore_components(df_a, df_b, ventana)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["sigma"] = sigma
    out["zscore"] = zscore
    out["vol_min"] = vol_min
    out["umbral_z"] = umbral_z
    out["umbral_salida"] = umbral_salida
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, vol_min, hold_max):
    log_ratio, media, sigma, zscore = _zscore_components(df_a, df_b, ventana)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    vol_ok = sigma > vol_min

    z = zscore.to_numpy()
    vol_ok_arr = vol_ok.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z[i]
        valido = vol_ok_arr[i] and not np.isnan(zi)

        if posicion == 0:
            if valido and zi < -umbral_z:
                entradas_largo.iat[i] = True
                posicion = 1
                barras_en_pos = 0
            elif valido and zi > umbral_z:
                entradas_corto.iat[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salir = (valido and zi >= -umbral_salida) or (not valido) or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo.iat[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = (valido and zi <= umbral_salida) or (not valido) or (barras_en_pos >= hold_max)
            if salir:
                salidas_corto.iat[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto