import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (2, 10, "int"),
    "vent_n": (10, 80, "int"),
    "choque_sigma": (0.5, 3.0, "float"),
    "exceso_sigma": (0.2, 1.5, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df_a, df_b, k, vent_n, choque_sigma, exceso_sigma, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    ret_a = np.log(close_a).diff()
    ret_b = np.log(close_b).diff()

    rn = ret_a.rolling(k).sum()
    rs = ret_b.rolling(k).sum()

    sigma_s = ret_b.rolling(vent_n).std()

    cov_ab = ret_a.rolling(vent_n).cov(ret_b)
    var_b = ret_b.rolling(vent_n).var()
    beta_ref = cov_ab / var_b

    raiz_k = math.sqrt(k)
    umbral_choque = choque_sigma * sigma_s * raiz_k
    umbral_exceso = exceso_sigma * sigma_s * raiz_k

    exceso = rn - beta_ref * rs

    df = pd.DataFrame(
        {
            "rn": rn,
            "rs": rs,
            "sigma_s": sigma_s,
            "beta_ref": beta_ref,
            "umbral_choque": umbral_choque,
            "umbral_exceso": umbral_exceso,
            "exceso": exceso,
        },
        index=idx,
    )
    return df


def generate_signals(df_a, df_b, k, vent_n, choque_sigma, exceso_sigma, hold_max):
    ind = indicators(df_a, df_b, k, vent_n, choque_sigma, exceso_sigma, hold_max)
    idx = ind.index
    n = len(idx)

    rn = ind["rn"]
    rs = ind["rs"]
    beta_ref = ind["beta_ref"]
    umbral_choque = ind["umbral_choque"]
    umbral_exceso = ind["umbral_exceso"]
    exceso = ind["exceso"]

    shock_down = (rs < -umbral_choque) & (rn < 0)
    shock_up = (rs > umbral_choque) & (rn > 0)

    barato = shock_down & (rn < (beta_ref * rs - umbral_exceso))
    caro = shock_up & (rn > (beta_ref * rs + umbral_exceso))

    valid = ind[["rn", "rs", "sigma_s", "beta_ref", "exceso"]].notna().all(axis=1)
    barato = (barato & valid).values
    caro = (caro & valid).values
    exceso_vals = exceso.values
    valid_vals = valid.values

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    state = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    entry_i = -1

    for i in range(n):
        if state == 0:
            if barato[i]:
                entradas_largo.iloc[i] = True
                state = 1
                entry_i = i
            elif caro[i]:
                entradas_corto.iloc[i] = True
                state = -1
                entry_i = i
        elif state == 1:
            bars_held = i - entry_i
            cond_exit = (valid_vals[i] and exceso_vals[i] >= 0.0) or (bars_held >= hold_max)
            if cond_exit:
                salidas_largo.iloc[i] = True
                state = 0
                entry_i = -1
        elif state == -1:
            bars_held = i - entry_i
            cond_exit = (valid_vals[i] and exceso_vals[i] <= 0.0) or (bars_held >= hold_max)
            if cond_exit:
                salidas_corto.iloc[i] = True
                state = 0
                entry_i = -1

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto