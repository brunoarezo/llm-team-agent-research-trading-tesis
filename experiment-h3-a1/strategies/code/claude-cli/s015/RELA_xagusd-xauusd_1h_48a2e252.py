import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (40, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "vol_mult_ag": (1.1, 2.1, "float"),
    "vol_mult_au": (0.8, 1.6, "float"),
    "max_barras": (4, 12, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, vol_mult_ag, vol_mult_au, max_barras):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    close_a = a["close"]
    close_b = b["close"]

    r_ag = np.log(close_a / close_a.shift(1))
    r_au = np.log(close_b / close_b.shift(1))

    cov_roll = r_ag.rolling(ventana).cov(r_au)
    var_roll = r_au.rolling(ventana).var()
    beta_raw = cov_roll / var_roll
    beta = beta_raw.shift(1)  # excluye la barra en curso

    e = r_ag - beta * r_au
    s = e.rolling(ventana).std().shift(1)  # desviacion sobre las M barras previas
    z = e / s

    vol_a_media = a["volume"].rolling(ventana).mean().shift(1)
    vol_b_media = b["volume"].rolling(ventana).mean().shift(1)
    vol_ratio_ag = a["volume"] / vol_a_media
    vol_ratio_au = b["volume"] / vol_b_media

    umbral_entrada = umbral_z * s

    out = pd.DataFrame(
        {
            "r_ag": r_ag,
            "r_au": r_au,
            "beta": beta,
            "residuo_e": e,
            "s_residuo": s,
            "z_residuo": z,
            "vol_ratio_ag": vol_ratio_ag,
            "vol_ratio_au": vol_ratio_au,
            "umbral_entrada": umbral_entrada,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, vol_mult_ag, vol_mult_au, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_z, vol_mult_ag, vol_mult_au, max_barras)
    idx = ind.index

    e = ind["residuo_e"]
    s = ind["s_residuo"]
    thr = ind["umbral_entrada"]
    vol_ratio_ag = ind["vol_ratio_ag"]
    vol_ratio_au = ind["vol_ratio_au"]

    cond_valid = e.notna() & s.notna() & (s > 0) & vol_ratio_ag.notna() & vol_ratio_au.notna()
    cond_vol = (vol_ratio_ag > vol_mult_ag) & (vol_ratio_au < vol_mult_au)
    cond_barato = cond_valid & cond_vol & (e < -thr)  # spread barato: largo
    cond_caro = cond_valid & cond_vol & (e > thr)     # spread caro: corto

    n = len(idx)
    e_vals = e.values
    thr_vals = thr.values
    cond_barato_vals = cond_barato.values
    cond_caro_vals = cond_caro.values

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    cum_e = 0.0
    barras_en_pos = 0
    thr_entry = 0.0

    for i in range(n):
        e_i = e_vals[i]
        if np.isnan(e_i):
            continue

        if posicion == 0:
            if cond_barato_vals[i]:
                posicion = 1
                cum_e = e_i
                barras_en_pos = 1
                thr_entry = thr_vals[i]
                entradas_largo_arr[i] = True
            elif cond_caro_vals[i]:
                posicion = -1
                cum_e = e_i
                barras_en_pos = 1
                thr_entry = thr_vals[i]
                entradas_corto_arr[i] = True

        elif posicion == 1:
            cum_e += e_i
            barras_en_pos += 1
            salir = (cum_e >= 0.0) or (barras_en_pos >= max_barras) or (cum_e <= -2.0 * thr_entry)
            if salir:
                salidas_largo_arr[i] = True
                posicion = 0
                cum_e = 0.0
                barras_en_pos = 0
                thr_entry = 0.0

        elif posicion == -1:
            cum_e += e_i
            barras_en_pos += 1
            salir = (cum_e <= 0.0) or (barras_en_pos >= max_barras) or (cum_e >= 2.0 * thr_entry)
            if salir:
                salidas_corto_arr[i] = True
                posicion = 0
                cum_e = 0.0
                barras_en_pos = 0
                thr_entry = 0.0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto