import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_impulso": (2, 12, "int"),
    "vol_n": (30, 300, "int"),
    "k_atr": (1.0, 4.0, "float"),
    "max_beta": (0.3, 1.5, "float"),
    "frac_rev": (0.3, 0.9, "float"),
}


def indicators(df_a, df_b, n_impulso, vol_n, k_atr, max_beta, frac_rev):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)

    impulso = s - s.shift(n_impulso)

    ds = s.diff()
    vol_barra = ds.rolling(window=vol_n, min_periods=vol_n).std()
    v_t = vol_barra * math.sqrt(n_impulso)

    umbral = k_atr * v_t

    ret_b = np.log(close_b) - np.log(close_b.shift(n_impulso))

    filtro_no_beta = ret_b.abs() < (max_beta * impulso.abs())

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["impulso"] = impulso
    out["v_t"] = v_t
    out["umbral"] = umbral
    out["ret_b"] = ret_b
    out["filtro_no_beta"] = filtro_no_beta
    out["s_ref"] = s.shift(n_impulso)

    return out


def generate_signals(df_a, df_b, n_impulso, vol_n, k_atr, max_beta, frac_rev):
    ind = indicators(df_a, df_b, n_impulso, vol_n, k_atr, max_beta, frac_rev)

    s = ind["s"]
    impulso = ind["impulso"]
    umbral = ind["umbral"]
    filtro_no_beta = ind["filtro_no_beta"]
    s_ref = ind["s_ref"]

    valido = umbral.notna() & impulso.notna() & filtro_no_beta

    spread_barato = valido & (impulso < -umbral)
    spread_caro = valido & (impulso > umbral)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    sb = spread_barato.to_numpy()
    sc = spread_caro.to_numpy()
    s_arr = s.to_numpy()
    sref_arr = s_ref.to_numpy()
    impulso_arr = impulso.to_numpy()

    hold_max = max(n_impulso * 4, 20)

    en_largo = False
    en_corto = False
    entrada_idx = -1
    s_entrada_ref = np.nan
    impulso_entrada = np.nan

    for i in range(n):
        if en_largo:
            barras_transcurridas = i - entrada_idx
            objetivo = s_entrada_ref + (1.0 - frac_rev) * impulso_entrada
            recuperado = s_arr[i] >= objetivo
            if recuperado or barras_transcurridas >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
            continue

        if en_corto:
            barras_transcurridas = i - entrada_idx
            objetivo = s_entrada_ref + (1.0 - frac_rev) * impulso_entrada
            recuperado = s_arr[i] <= objetivo
            if recuperado or barras_transcurridas >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
            continue

        if sb[i] and not sc[i]:
            entradas_largo.iloc[i] = True
            en_largo = True
            entrada_idx = i
            s_entrada_ref = sref_arr[i]
            impulso_entrada = impulso_arr[i]
        elif sc[i] and not sb[i]:
            entradas_corto.iloc[i] = True
            en_corto = True
            entrada_idx = i
            s_entrada_ref = sref_arr[i]
            impulso_entrada = impulso_arr[i]

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto