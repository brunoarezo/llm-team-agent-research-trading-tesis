import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "disp_max": (1.1, 3.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, disp_max, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    r = log_a - log_b
    media = r.rolling(ventana, min_periods=ventana).mean()
    desv = r.rolling(ventana, min_periods=ventana).std()

    z = (r - media) / desv

    mediana_desv = desv.rolling(250, min_periods=ventana).median()
    disp_ratio = desv / mediana_desv
    regimen_estable = disp_ratio <= disp_max

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["disp_ratio"] = disp_ratio
    out["regimen_estable"] = regimen_estable
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, disp_max, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, disp_max, hold_max)
    z = ind["z"]
    estable = ind["regimen_estable"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    estable_vals = estable.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ei = estable_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if ei and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif ei and zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) <= umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) <= umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto