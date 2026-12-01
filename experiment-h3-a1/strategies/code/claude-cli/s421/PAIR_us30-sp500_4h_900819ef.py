import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_z": (50, 250, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "barras_max": (10, 80, "int"),
}


def indicators(df_a, df_b, ventana_z, z_entrada, z_salida, barras_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    log_ratio_shift = log_ratio.shift(1)

    media = log_ratio_shift.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desv = log_ratio_shift.rolling(window=ventana_z, min_periods=ventana_z).std()

    z = (log_ratio_shift - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["log_ratio_shift"] = log_ratio_shift
    out["media_movil"] = media
    out["desv_movil"] = desv
    out["z_score"] = z

    return out


def generate_signals(df_a, df_b, ventana_z, z_entrada, z_salida, barras_max):
    ind = indicators(df_a, df_b, ventana_z, z_entrada, z_salida, barras_max)
    z = ind["z_score"]

    index = df_a.index
    n = len(index)

    entradas_largo = pd.Series(False, index=index)
    salidas_largo = pd.Series(False, index=index)
    entradas_corto = pd.Series(False, index=index)
    salidas_corto = pd.Series(False, index=index)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < z_salida or barras_en_posicion >= barras_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < z_salida or barras_en_posicion >= barras_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto