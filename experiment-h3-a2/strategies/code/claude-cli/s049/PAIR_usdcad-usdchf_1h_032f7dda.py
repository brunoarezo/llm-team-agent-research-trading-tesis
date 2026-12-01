import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.0, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, hold_max):
    ventana = int(ventana)

    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # log-ratio del spread: r = log(usdcad) - log(usdchf)
    r = log_a - log_b

    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()

    z = (r - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(
        {
            "log_ratio": r,
            "media_movil": media,
            "desv_std": desv,
            "zscore": z,
        },
        index=r.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida_z, hold_max):
    ventana = int(ventana)
    hold_max = int(hold_max)

    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, hold_max)
    z = ind["zscore"]
    idx = z.index
    z_vals = z.values

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # 0 = sin posicion, 1 = largo spread (largo A / corto B), -1 = corto spread
    posicion = 0
    barras_en_pos = 0

    n = len(idx)
    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida_z or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida_z or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto