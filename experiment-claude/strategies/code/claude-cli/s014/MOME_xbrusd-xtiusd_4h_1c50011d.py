import pandas as pd
import numpy as np

PARAM_SPACE = {
    "M": (20, 120, "int"),
    "L": (100, 400, "int"),
    "umbral_z": (0.5, 3.0, "float"),
    "max_barras": (15, 80, "int"),
}


def indicators(df_a, df_b, M, L, umbral_z, max_barras):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)
    s_mean_M = s.rolling(window=M, min_periods=M).mean()
    d = s - s.shift(M)
    d_std_L = d.rolling(window=L, min_periods=L).std()

    z = d / d_std_L

    out = pd.DataFrame(index=s.index)
    out["s"] = s
    out["s_mean_M"] = s_mean_M
    out["d"] = d
    out["d_std_L"] = d_std_L
    out["z"] = z
    return out


def generate_signals(df_a, df_b, M, L, umbral_z, max_barras):
    ind = indicators(df_a, df_b, M, L, umbral_z, max_barras)

    s = ind["s"]
    s_mean_M = ind["s_mean_M"]
    z = ind["z"]
    d = ind["d"]

    valid = s.notna() & s_mean_M.notna() & z.notna() & d.notna()

    cond_barato = valid & (z > umbral_z) & (s > s_mean_M)
    cond_caro = valid & (z < -umbral_z) & (s < s_mean_M)

    n = len(s)
    entradas_largo = pd.Series(False, index=s.index)
    salidas_largo = pd.Series(False, index=s.index)
    entradas_corto = pd.Series(False, index=s.index)
    salidas_corto = pd.Series(False, index=s.index)

    position = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    s_vals = s.values
    s_mean_vals = s_mean_M.values
    d_vals = d.values
    cond_barato_vals = cond_barato.values
    cond_caro_vals = cond_caro.values
    valid_vals = valid.values

    d_sign_entrada = 0

    for i in range(n):
        if not valid_vals[i]:
            continue

        if position == 0:
            if cond_barato_vals[i]:
                entradas_largo.iloc[i] = True
                position = 1
                barras_en_pos = 0
                d_sign_entrada = 1
            elif cond_caro_vals[i]:
                entradas_corto.iloc[i] = True
                position = -1
                barras_en_pos = 0
                d_sign_entrada = -1
        elif position == 1:
            barras_en_pos += 1
            d_actual = d_vals[i]
            d_sign_actual = 1 if d_actual > 0 else (-1 if d_actual < 0 else 0)
            cruce_en_contra = s_vals[i] < s_mean_vals[i]
            reversion_dominancia = (d_sign_actual != 0) and (d_sign_actual != d_sign_entrada)
            tiempo_limite = barras_en_pos >= max_barras

            if reversion_dominancia or cruce_en_contra or tiempo_limite:
                salidas_largo.iloc[i] = True
                position = 0
                barras_en_pos = 0
        elif position == -1:
            barras_en_pos += 1
            d_actual = d_vals[i]
            d_sign_actual = 1 if d_actual > 0 else (-1 if d_actual < 0 else 0)
            cruce_en_contra = s_vals[i] > s_mean_vals[i]
            reversion_dominancia = (d_sign_actual != 0) and (d_sign_actual != d_sign_entrada)
            tiempo_limite = barras_en_pos >= max_barras

            if reversion_dominancia or cruce_en_contra or tiempo_limite:
                salidas_corto.iloc[i] = True
                position = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto