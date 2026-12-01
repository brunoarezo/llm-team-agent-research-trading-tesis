import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "max_barras": (5, 100, "int"),
    "z_stop": (2.5, 5.0, "float"),
}


def _spread_y_zscore(df_a, df_b, ventana):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    zscore = (spread - media) / desviacion.replace(0.0, np.nan)

    return idx, spread, media, desviacion, zscore


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, max_barras, z_stop):
    idx, spread, media, desviacion, zscore = _spread_y_zscore(df_a, df_b, ventana)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["zscore"] = zscore
    out["umbral_z_sup"] = umbral_z
    out["umbral_z_inf"] = -umbral_z
    out["z_stop_sup"] = z_stop
    out["z_stop_inf"] = -z_stop
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, max_barras, z_stop):
    idx, spread, media, desviacion, zscore = _spread_y_zscore(df_a, df_b, ventana)
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z = zscore.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barra_entrada = -1

    for t in range(n):
        zt = z[t]
        if np.isnan(zt):
            continue

        if posicion == 0:
            if zt < -umbral_z:
                posicion = 1
                barra_entrada = t
                entradas_largo.iat[t] = True
            elif zt > umbral_z:
                posicion = -1
                barra_entrada = t
                entradas_corto.iat[t] = True

        elif posicion == 1:
            barras_en_posicion = t - barra_entrada
            romper_cointegracion = zt < -z_stop
            volver_a_cero = zt >= -umbral_salida
            tiempo_agotado = barras_en_posicion >= max_barras
            if romper_cointegracion or volver_a_cero or tiempo_agotado:
                salidas_largo.iat[t] = True
                posicion = 0
                barra_entrada = -1

        elif posicion == -1:
            barras_en_posicion = t - barra_entrada
            romper_cointegracion = zt > z_stop
            volver_a_cero = zt <= umbral_salida
            tiempo_agotado = barras_en_posicion >= max_barras
            if romper_cointegracion or volver_a_cero or tiempo_agotado:
                salidas_corto.iat[t] = True
                posicion = 0
                barra_entrada = -1

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto