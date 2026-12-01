import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.1, 1.5, "float"),
    "percentil_compresion": (20, 60, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, percentil_compresion, hold_max):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    log_ratio = np.log(a["close"] / b["close"])
    media = log_ratio.rolling(ventana, min_periods=ventana).mean()
    desviacion = log_ratio.rolling(ventana, min_periods=ventana).std()
    zscore = (log_ratio - media) / desviacion

    rango_rel_a = (a["high"] - a["low"]) / a["close"]
    rango_rel_b = (b["high"] - b["low"]) / b["close"]
    actividad = (rango_rel_a + rango_rel_b) / 2.0
    actividad_media3 = actividad.rolling(3, min_periods=3).mean()

    q = percentil_compresion / 100.0
    umbral_actividad = actividad_media3.rolling(ventana, min_periods=ventana).quantile(q)
    comprimido = (actividad_media3 <= umbral_actividad).astype(float)

    df = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "desviacion": desviacion,
            "zscore": zscore,
            "actividad_media3": actividad_media3,
            "umbral_actividad": umbral_actividad,
            "comprimido": comprimido,
        },
        index=idx,
    )
    return df


def generate_signals(df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, percentil_compresion, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, percentil_compresion, hold_max)

    entradas_largo = pd.Series(False, index=ind.index)
    salidas_largo = pd.Series(False, index=ind.index)
    entradas_corto = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    zscore = ind["zscore"].values
    comprimido = ind["comprimido"].values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(len(ind)):
        z = zscore[i]
        comp = comprimido[i]

        if np.isnan(z) or np.isnan(comp):
            continue

        if posicion == 0:
            if z < -umbral_entrada_z and comp == 1.0:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif z > umbral_entrada_z and comp == 1.0:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(z) < umbral_salida_z or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(z) < umbral_salida_z or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto