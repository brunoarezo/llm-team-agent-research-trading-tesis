import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_largo": (60, 600, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.0, 0.75, "float"),
    "hold_max": (6, 60, "int"),
}


def _zscore(df_a, df_b, n_largo):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a - log_b
    media = s.rolling(window=n_largo, min_periods=n_largo).mean()
    desv = s.rolling(window=n_largo, min_periods=n_largo).std()
    z = (s - media) / desv
    return s, media, desv, z


def indicators(df_a, df_b, n_largo, z_entrada, z_salida, hold_max):
    s, media, desv, z = _zscore(df_a, df_b, n_largo)
    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, n_largo, z_entrada, z_salida, hold_max):
    _, _, _, z = _zscore(df_a, df_b, n_largo)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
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
            if abs(zi) < z_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < z_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto