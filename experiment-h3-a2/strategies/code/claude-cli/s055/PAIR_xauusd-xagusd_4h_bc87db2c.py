import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_tendencia": (0.2, 3.0, "float"),
    "horizonte_salida": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_tendencia, horizonte_salida):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    log_ratio = log_a - log_b

    ventana_larga = 4 * ventana

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    std = log_ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (log_ratio - media) / std

    media_larga = log_ratio.rolling(window=ventana_larga, min_periods=ventana_larga).mean()
    std_larga = log_ratio.rolling(window=ventana_larga, min_periods=ventana_larga).std()
    tendencia = (media - media_larga).abs() / std_larga

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["std"] = std
    out["z"] = z
    out["media_larga"] = media_larga
    out["std_larga"] = std_larga
    out["tendencia"] = tendencia
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_tendencia, horizonte_salida):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_tendencia, horizonte_salida)
    z_vals = ind["z"].to_numpy()
    tend_vals = ind["tendencia"].to_numpy()
    n = len(z_vals)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        ti = tend_vals[i]
        valido = not (np.isnan(zi) or np.isnan(ti))

        if posicion == 0:
            if valido and ti < umbral_tendencia:
                if zi < -umbral_z:
                    entradas_largo[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                elif zi > umbral_z:
                    entradas_corto[i] = True
                    posicion = -1
                    barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            cruzo_cero = valido and zi >= 0.0
            tiempo_agotado = barras_en_posicion >= horizonte_salida
            if cruzo_cero or tiempo_agotado:
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            cruzo_cero = valido and zi <= 0.0
            tiempo_agotado = barras_en_posicion >= horizonte_salida
            if cruzo_cero or tiempo_agotado:
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    idx = ind.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )