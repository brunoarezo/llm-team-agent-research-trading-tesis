import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.0, "float"),
    "amp_min": (0.005, 0.05, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, amp_min, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    out = pd.DataFrame(index=spread.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["amp_ok"] = desv >= amp_min

    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, amp_min, hold_max):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, amp_min, hold_max)
    z = ind["z"]
    amp_ok = ind["amp_ok"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = z.notna() & amp_ok.notna()

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_pos = 0

    z_vals = z.values
    amp_vals = amp_ok.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            continue

        zi = z_vals[i]
        amp_i = amp_vals[i]

        if estado == 0:
            if amp_i and zi <= -z_in:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif amp_i and zi >= z_in:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if abs(zi) <= z_out or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if abs(zi) <= z_out or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto