import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_act": (1.2, 4.0, "float"),
    "max_barras": (5, 60, "int"),
}


def indicators(df_a, df_b, n_z, umbral_z, umbral_act, max_barras):
    n_z = int(n_z)

    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(n_z, min_periods=n_z).mean()
    desv = spread.rolling(n_z, min_periods=n_z).std()
    z = (spread - media) / desv

    vol_a = df_a["volume"]
    vol_b = df_b["volume"]
    media_vol_a = vol_a.rolling(n_z, min_periods=n_z).mean()
    media_vol_b = vol_b.rolling(n_z, min_periods=n_z).mean()

    ratio_act_a = vol_a / media_vol_a
    ratio_act_b = vol_b / media_vol_b

    filtro_asimetria = (
        ((ratio_act_a > umbral_act) & (ratio_act_b < umbral_act))
        | ((ratio_act_b > umbral_act) & (ratio_act_a < umbral_act))
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["ratio_act_a"] = ratio_act_a
    out["ratio_act_b"] = ratio_act_b
    out["filtro_asimetria"] = filtro_asimetria

    return out


def generate_signals(df_a, df_b, n_z, umbral_z, umbral_act, max_barras):
    ind = indicators(df_a, df_b, n_z, umbral_z, umbral_act, max_barras)
    z = ind["z"]
    filtro = ind["filtro_asimetria"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    cond_entra_largo = (z < -umbral_z) & filtro
    cond_entra_corto = (z > umbral_z) & filtro
    cond_sale_umbral = z.abs() < 0.4

    z_vals = z.to_numpy()
    cond_entra_largo_arr = cond_entra_largo.to_numpy()
    cond_entra_corto_arr = cond_entra_corto.to_numpy()
    cond_sale_umbral_arr = cond_sale_umbral.to_numpy()
    valid = (~np.isnan(z_vals))

    en_largo = pd.Series(False, index=idx).to_numpy()
    en_corto = pd.Series(False, index=idx).to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    ent_largo_arr = np.zeros(n, dtype=bool)
    sal_largo_arr = np.zeros(n, dtype=bool)
    ent_corto_arr = np.zeros(n, dtype=bool)
    sal_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid[i]:
            continue

        if posicion == 1:
            barras_en_pos += 1
            salir = cond_sale_umbral_arr[i] or barras_en_pos >= max_barras
            if salir:
                sal_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = cond_sale_umbral_arr[i] or barras_en_pos >= max_barras
            if salir:
                sal_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if cond_entra_largo_arr[i]:
                ent_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cond_entra_corto_arr[i]:
                ent_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_largo_arr, index=idx)
    salidas_largo = pd.Series(sal_largo_arr, index=idx)
    entradas_corto = pd.Series(ent_corto_arr, index=idx)
    salidas_corto = pd.Series(sal_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto