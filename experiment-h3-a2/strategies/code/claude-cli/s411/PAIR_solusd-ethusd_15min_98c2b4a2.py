import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_vent": (20, 320, "int"),
    "z_entrada": (1.2, 3.5, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "mult_act": (1.2, 3.5, "float"),
    "hold_max": (4, 80, "int"),
}


def indicators(df_a, df_b, n_vent, z_entrada, z_salida, mult_act, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a / close_b)
    media = log_ratio.rolling(n_vent, min_periods=n_vent).mean()
    desv = log_ratio.rolling(n_vent, min_periods=n_vent).std()
    zscore = (log_ratio - media) / desv.replace(0.0, np.nan)

    vol_a = df_a["volume"]
    vol_b = df_b["volume"]
    med_vol_a = vol_a.rolling(n_vent, min_periods=n_vent).median()
    med_vol_b = vol_b.rolling(n_vent, min_periods=n_vent).median()

    ratio_act_a = vol_a / med_vol_a.replace(0.0, np.nan)
    ratio_act_b = vol_b / med_vol_b.replace(0.0, np.nan)

    asimetria_a_activa = (ratio_act_a >= mult_act) & (ratio_act_b < mult_act)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["ratio_act_a"] = ratio_act_a
    out["ratio_act_b"] = ratio_act_b
    out["asimetria_a_activa"] = asimetria_a_activa
    return out


def generate_signals(df_a, df_b, n_vent, z_entrada, z_salida, mult_act, hold_max):
    ind = indicators(df_a, df_b, n_vent, z_entrada, z_salida, mult_act, hold_max)
    zscore = ind["zscore"]
    asimetria = ind["asimetria_a_activa"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = zscore.notna() & asimetria.notna()

    z_vals = zscore.values
    asim_vals = asimetria.values
    valid_vals = valid.values

    estado = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            if estado != 0:
                barras_en_pos += 1
            continue

        z = z_vals[i]
        asim = asim_vals[i]

        if estado == 0:
            if z < -z_entrada and asim:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif z > z_entrada and asim:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if abs(z) < z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if abs(z) < z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto