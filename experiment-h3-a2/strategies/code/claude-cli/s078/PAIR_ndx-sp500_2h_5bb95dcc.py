import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "salida_z": (0.1, 1.5, "float"),
    "ratio_disp": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, z_n, umbral_z, salida_z, ratio_disp, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(z_n).mean()
    desv = spread.rolling(z_n).std()
    zscore = (spread - media) / desv

    rango_rel_a = (df_a["high"] - df_a["low"]) / close_a
    rango_rel_b = (df_b["high"] - df_b["low"]) / close_b

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["rango_rel_a"] = rango_rel_a
    out["rango_rel_b"] = rango_rel_b
    out["disp_ratio_a_sobre_b"] = rango_rel_a / rango_rel_b
    out["disp_ratio_b_sobre_a"] = rango_rel_b / rango_rel_a

    return out


def generate_signals(df_a, df_b, z_n, umbral_z, salida_z, ratio_disp, hold_max):
    ind = indicators(df_a, df_b, z_n, umbral_z, salida_z, ratio_disp, hold_max)

    zscore = ind["zscore"]
    rango_rel_a = ind["rango_rel_a"]
    rango_rel_b = ind["rango_rel_b"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    # Condiciones crudas de entrada por dislocación de amplitud relativa.
    # Largo el spread (A barato frente a B): z bajo umbral negativo y la pata
    # que se vende (B, en la que estamos "cortos" via el spread barato) muestra
    # expansión de rango frente a A -> flujo mecanico sobre B, no sobre A.
    cond_barato = (zscore < -umbral_z) & (rango_rel_b > rango_rel_a * ratio_disp)
    # Caro el spread (A caro frente a B): z alto y A muestra la expansión de
    # rango frente a B -> flujo mecanico sobre A.
    cond_caro = (zscore > umbral_z) & (rango_rel_a > rango_rel_b * ratio_disp)

    valid = zscore.notna() & rango_rel_a.notna() & rango_rel_b.notna()
    cond_barato = cond_barato & valid
    cond_caro = cond_caro & valid

    en_posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = zscore.values
    barato_vals = cond_barato.values
    caro_vals = cond_caro.values
    valid_vals = valid.values

    e_largo = np.zeros(n, dtype=bool)
    s_largo = np.zeros(n, dtype=bool)
    e_corto = np.zeros(n, dtype=bool)
    s_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            if en_posicion != 0:
                barras_en_posicion += 1
            continue

        if en_posicion == 0:
            if barato_vals[i]:
                e_largo[i] = True
                en_posicion = 1
                barras_en_posicion = 0
            elif caro_vals[i]:
                e_corto[i] = True
                en_posicion = -1
                barras_en_posicion = 0
        elif en_posicion == 1:
            barras_en_posicion += 1
            if z_vals[i] > -salida_z or barras_en_posicion >= hold_max:
                s_largo[i] = True
                en_posicion = 0
                barras_en_posicion = 0
        elif en_posicion == -1:
            barras_en_posicion += 1
            if z_vals[i] < salida_z or barras_en_posicion >= hold_max:
                s_corto[i] = True
                en_posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(e_largo, index=df_a.index)
    salidas_largo = pd.Series(s_largo, index=df_a.index)
    entradas_corto = pd.Series(e_corto, index=df_a.index)
    salidas_corto = pd.Series(s_corto, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto