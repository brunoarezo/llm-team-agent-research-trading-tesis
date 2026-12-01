import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "exp_mult": (1.1, 3.0, "float"),
    "hold_max": (20, 300, "int"),
}


def _compute_core(df_a, df_b, z_ventana, exp_mult):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    d = np.log(close_a) - np.log(close_b)
    media = d.rolling(z_ventana).mean()
    desv = d.rolling(z_ventana).std()
    z = (d - media) / desv

    # cambios del diferencial (volatilidad del propio spread)
    delta_d = d.diff()
    exp_ventana = max(5, z_ventana // 4)
    vol_reciente = delta_d.rolling(exp_ventana).std()
    vol_mediana = vol_reciente.rolling(300, min_periods=30).median()
    expansion = vol_reciente > (exp_mult * vol_mediana)

    out = pd.DataFrame(index=idx)
    out["d"] = d
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_reciente"] = vol_reciente
    out["vol_mediana"] = vol_mediana
    out["expansion"] = expansion
    return out


def indicators(df_a, df_b, z_ventana, z_entrada, z_salida, exp_mult, hold_max):
    out = _compute_core(df_a, df_b, z_ventana, exp_mult)
    out["z_entrada"] = z_entrada
    out["z_salida"] = z_salida
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, z_ventana, z_entrada, z_salida, exp_mult, hold_max):
    core = _compute_core(df_a, df_b, z_ventana, exp_mult)
    z = core["z"]
    expansion = core["expansion"]

    idx = core.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    exp_vals = expansion.values

    posicion = 0  # 0 flat, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        expi = bool(exp_vals[i]) if not pd.isna(exp_vals[i]) else False

        if math.isnan(zi):
            continue

        if posicion == 0:
            if zi < -z_entrada and expi:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_entrada and expi:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto