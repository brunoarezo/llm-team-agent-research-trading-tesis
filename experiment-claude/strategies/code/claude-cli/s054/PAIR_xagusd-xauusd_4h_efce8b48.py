import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ret": (2, 15, "int"),
    "vol_n": (10, 80, "int"),
    "entry_k": (1.0, 3.5, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df_a, df_b, n_ret, vol_n, entry_k, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r_a = log_a - log_a.shift(n_ret)
    r_b = log_b - log_b.shift(n_ret)

    d_raw = r_b - r_a

    vol_d = d_raw.rolling(vol_n).std()

    d_z = d_raw / vol_d

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d_raw"] = d_raw
    out["vol_d"] = vol_d
    out["d_z"] = d_z
    return out


def generate_signals(df_a, df_b, n_ret, vol_n, entry_k, hold_max):
    ind = indicators(df_a, df_b, n_ret, vol_n, entry_k, hold_max)
    d_z = ind["d_z"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = d_z.notna()

    # Estado: 0 = plano, 1 = largo spread (comprar B/plata, vender A/oro),
    # -1 = corto spread (comprar A/oro, vender B/plata)
    state = 0
    bars_in_pos = 0

    d_z_vals = d_z.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            continue

        z = d_z_vals[i]

        if state == 0:
            # d = r_b - r_a muy negativo => plata cayó relativo a oro => plata barata
            # => largo spread (comprar plata=B, vender oro=A)
            if z < -entry_k:
                entradas_largo.iloc[i] = True
                state = 1
                bars_in_pos = 1
            elif z > entry_k:
                entradas_corto.iloc[i] = True
                state = -1
                bars_in_pos = 1
        elif state == 1:
            bars_in_pos += 1
            if z >= 0.0 or bars_in_pos > hold_max:
                salidas_largo.iloc[i] = True
                state = 0
                bars_in_pos = 0
        elif state == -1:
            bars_in_pos += 1
            if z <= 0.0 or bars_in_pos > hold_max:
                salidas_corto.iloc[i] = True
                state = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto