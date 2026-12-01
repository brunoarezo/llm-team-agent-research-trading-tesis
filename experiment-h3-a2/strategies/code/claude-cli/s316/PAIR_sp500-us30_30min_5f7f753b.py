import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
    "vol_mult": (1.2, 4.0, "float"),
}


def indicators(df_a, df_b, z_window, z_entrada, z_salida, hold_max, vol_mult):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)

    media = log_spread.rolling(window=z_window, min_periods=z_window).mean()
    desvio = log_spread.rolling(window=z_window, min_periods=z_window).std()

    z_score = (log_spread - media) / desvio.replace(0.0, np.nan)

    ret_spread = log_spread.diff()
    vol_realizada = ret_spread.rolling(window=z_window, min_periods=z_window).std()
    vol_mediana = vol_realizada.rolling(window=z_window, min_periods=z_window).median()

    out = pd.DataFrame(index=df_a.index)
    out["log_spread"] = log_spread
    out["media"] = media
    out["desvio"] = desvio
    out["z_score"] = z_score
    out["vol_realizada"] = vol_realizada
    out["vol_mediana"] = vol_mediana

    return out


def generate_signals(df_a, df_b, z_window, z_entrada, z_salida, hold_max, vol_mult):
    ind = indicators(df_a, df_b, z_window, z_entrada, z_salida, hold_max, vol_mult)

    z = ind["z_score"]
    vol_ok = ind["vol_realizada"] <= (ind["vol_mediana"] * vol_mult)

    valid = z.notna() & vol_ok.fillna(False)

    entradas_largo = valid & (z < -z_entrada)
    entradas_corto = valid & (z > z_entrada)

    salida_reversion = z.abs() < z_salida

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    idx = df_a.index
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salida_rev_arr = salida_reversion.to_numpy()

    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)
    entradas_largo_final = np.zeros(n, dtype=bool)
    entradas_corto_final = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if salida_rev_arr[i] or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if salida_rev_arr[i] or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo_arr[i]:
                entradas_largo_final[i] = True
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                entradas_corto_final[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo_out = pd.Series(entradas_largo_final, index=idx)
    salidas_largo_out = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto_out = pd.Series(entradas_corto_final, index=idx)
    salidas_corto_out = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo_out, salidas_largo_out, entradas_corto_out, salidas_corto_out