import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_vol": (10, 80, "int"),
    "k_entrada": (1.0, 4.0, "float"),
    "ret_max": (0.0005, 0.02, "float"),
    "frac_rev": (0.3, 0.9, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df_a, df_b, n_vol, k_entrada, ret_max, frac_rev, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = np.log(close_a / close_a.shift(1))
    ret_b = np.log(close_b / close_b.shift(1))

    d = ret_b - ret_a
    d_std = d.rolling(window=n_vol, min_periods=n_vol).std()
    d_norm = d / d_std

    same_sign = (np.sign(ret_a) == np.sign(ret_b)) & (ret_a != 0) & (ret_b != 0)
    aislada = same_sign | (ret_a.abs() < ret_max)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["d"] = d
    out["d_std"] = d_std
    out["d_norm"] = d_norm
    out["aislada"] = aislada
    return out


def generate_signals(df_a, df_b, n_vol, k_entrada, ret_max, frac_rev, hold_max):
    ind = indicators(df_a, df_b, n_vol, k_entrada, ret_max, frac_rev, hold_max)
    d_norm = ind["d_norm"]
    aislada = ind["aislada"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = d_norm.notna() & aislada

    d_norm_vals = d_norm.values
    valid_vals = valid.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    d_entrada = 0.0
    barras_en_pos = 0

    for i in range(n):
        dn = d_norm_vals[i]
        v = valid_vals[i]

        if posicion == 0:
            if v and dn < -k_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                d_entrada = dn
                barras_en_pos = 0
            elif v and dn > k_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                d_entrada = dn
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            recompuesta = False
            if not (math.isnan(dn) if isinstance(dn, float) else False):
                if posicion == 1 and d_entrada < 0:
                    objetivo = d_entrada * (1.0 - frac_rev)
                    if dn >= objetivo:
                        recompuesta = True
                elif posicion == -1 and d_entrada > 0:
                    objetivo = d_entrada * (1.0 - frac_rev)
                    if dn <= objetivo:
                        recompuesta = True

            agotado = barras_en_pos >= hold_max

            if recompuesta or agotado:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                d_entrada = 0.0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto