import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, ventana, z_entry, z_exit, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    ratio = log_a - log_b

    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (ratio - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, hold_max)
    z = ind["z"]
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    valid = ~np.isnan(z_vals)

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]

        if estado == 0:
            if zi < -z_entry:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif zi > z_entry:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0

        elif estado == 1:
            barras_en_pos += 1
            if abs(zi) < z_exit or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0

        elif estado == -1:
            barras_en_pos += 1
            if abs(zi) < z_exit or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto