import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ventana": (5, 40, "int"),
    "n_vol": (10, 80, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (4, 60, "int"),
}


def _normalized_return(df, n_ventana, n_vol):
    log_close = np.log(df["close"])
    ret_1 = log_close.diff()
    ret_acum = log_close - log_close.shift(n_ventana)
    vol = ret_1.rolling(n_vol).std()
    return ret_acum / vol


def indicators(df_a, df_b, n_ventana, n_vol, umbral_z, hold_max):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    norm_a = _normalized_return(a, n_ventana, n_vol)
    norm_b = _normalized_return(b, n_ventana, n_vol)

    spread = norm_a - norm_b

    out = pd.DataFrame(index=idx)
    out["norm_ret_a"] = norm_a
    out["norm_ret_b"] = norm_b
    out["spread"] = spread
    out["umbral_pos"] = umbral_z
    out["umbral_neg"] = -umbral_z

    return out


def generate_signals(df_a, df_b, n_ventana, n_vol, umbral_z, hold_max):
    ind = indicators(df_a, df_b, n_ventana, n_vol, umbral_z, hold_max)
    spread = ind["spread"]
    idx = spread.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    spread_vals = spread.values
    prev_sign = 0.0
    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        s = spread_vals[i]

        if not np.isfinite(s):
            prev_sign = prev_sign
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if s < -umbral_z:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif s > umbral_z:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            cruzo_cero = (prev_sign < 0 and s >= 0) or (prev_sign > 0 and s <= 0)
            expiro = bars_in_pos >= hold_max

            if position == 1 and (cruzo_cero or expiro):
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and (cruzo_cero or expiro):
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

        prev_sign = s

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto