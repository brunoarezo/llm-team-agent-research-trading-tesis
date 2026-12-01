import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_len": (40, 300, "int"),
    "z_in": (1.2, 3.0, "float"),
    "z_out": (0.2, 1.2, "float"),
    "hold_max": (20, 180, "int"),
}


def indicators(df_a, df_b, z_len, z_in, z_out, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=z_len, min_periods=z_len).mean()
    desv = spread.rolling(window=z_len, min_periods=z_len).std()

    z = (spread - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, z_len, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, z_len, z_in, z_out, hold_max)
    z = ind["z"]
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if estado == 0:
            if zi < -z_in:
                entradas_largo.iat[i] = True
                estado = 1
                barras_en_pos = 0
            elif zi > z_in:
                entradas_corto.iat[i] = True
                estado = -1
                barras_en_pos = 0

        elif estado == 1:
            barras_en_pos += 1
            if abs(zi) < z_out or barras_en_pos >= hold_max:
                salidas_largo.iat[i] = True
                estado = 0
                barras_en_pos = 0

        elif estado == -1:
            barras_en_pos += 1
            if abs(zi) < z_out or barras_en_pos >= hold_max:
                salidas_corto.iat[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto