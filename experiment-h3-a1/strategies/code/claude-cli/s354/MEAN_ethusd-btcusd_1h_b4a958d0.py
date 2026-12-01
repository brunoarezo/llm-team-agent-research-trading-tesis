import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (24, 240, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, z_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a / close_b)
    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()
    z = (r - media) / desv

    out = pd.DataFrame(index=r.index)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, z_stop, hold_max)
    z = ind["z"]
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_pos = 0

    z_vals = z.values

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if estado == 0:
            if zi < -z_in:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif zi > z_in:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if abs(zi) < z_out or abs(zi) > z_stop or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if abs(zi) < z_out or abs(zi) > z_stop or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto