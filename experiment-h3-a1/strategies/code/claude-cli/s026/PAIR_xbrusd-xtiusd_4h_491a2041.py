import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - media) / desviacion
    return spread, media, desviacion, zscore


def indicators(df_a, df_b, ventana, umbral_z, hold_max):
    spread, media, desviacion, zscore = _spread_zscore(df_a, df_b, ventana)

    # Se desplaza una barra para que la señal solo use información
    # disponible al cierre de la barra anterior.
    zscore_shifted = zscore.shift(1)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desviacion_spread"] = desviacion
    out["zscore"] = zscore
    out["zscore_shifted"] = zscore_shifted
    out["umbral_z"] = umbral_z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, hold_max):
    _, _, _, zscore = _spread_zscore(df_a, df_b, ventana)
    z = zscore.shift(1)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            cruce_a_cero = (posicion == 1 and zi >= 0) or (posicion == -1 and zi <= 0)
            tiempo_agotado = barras_en_posicion >= hold_max

            if cruce_a_cero or tiempo_agotado:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto