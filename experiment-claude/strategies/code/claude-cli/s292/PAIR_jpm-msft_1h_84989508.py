import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (30, 180, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "pendiente_n": (5, 60, "int"),
    "umbral_pendiente": (0.05, 0.8, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, pendiente_n, umbral_pendiente, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media) / desv

    pendiente = (media - media.shift(pendiente_n)) / pendiente_n
    pendiente_rel = pendiente.abs() / desv

    df = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "zscore": zscore,
            "pendiente_rel": pendiente_rel,
        },
        index=df_a.index,
    )

    return df


def generate_signals(df_a, df_b, ventana, umbral_z, pendiente_n, umbral_pendiente, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, pendiente_n, umbral_pendiente, hold_max)

    zscore = ind["zscore"]
    pendiente_rel = ind["pendiente_rel"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    no_deriva = pendiente_rel < umbral_pendiente
    umbral_ruptura = umbral_z * 2.5

    z_vals = zscore.values
    no_deriva_vals = no_deriva.values

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        z = z_vals[i]
        nd = no_deriva_vals[i]

        if np.isnan(z) or np.isnan(pendiente_rel.values[i]):
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if nd and z < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif nd and z > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            cierre = (z >= 0) or (barras_en_pos >= hold_max) or (z < -umbral_ruptura)
            if cierre:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            cierre = (z <= 0) or (barras_en_pos >= hold_max) or (z > umbral_ruptura)
            if cierre:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto