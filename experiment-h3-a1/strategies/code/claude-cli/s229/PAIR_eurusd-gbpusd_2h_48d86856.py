import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_window": (10, 60, "int"),
    "acum_window": (5, 40, "int"),
    "umbral_z": (0.5, 3.0, "float"),
    "ratio_dislocacion": (1.3, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, vol_window, acum_window, umbral_z, ratio_dislocacion, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = np.log(close_a / close_a.shift(1))
    ret_b = np.log(close_b / close_b.shift(1))

    std_a = ret_a.rolling(vol_window).std()
    std_b = ret_b.rolling(vol_window).std()

    z_a = ret_a / std_a
    z_b = ret_b / std_b

    spread_bar = z_a - z_b
    spread_acum = spread_bar.rolling(acum_window).sum()

    abs_ret_a = ret_a.abs()
    abs_ret_b = ret_b.abs()

    dislocacion_a = abs_ret_a > (ratio_dislocacion * abs_ret_b)
    dislocacion_b = abs_ret_b > (ratio_dislocacion * abs_ret_a)
    dislocacion_una_pata = dislocacion_a | dislocacion_b

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["std_a"] = std_a
    out["std_b"] = std_b
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["spread_bar"] = spread_bar
    out["spread_acum"] = spread_acum
    out["dislocacion_una_pata"] = dislocacion_una_pata

    return out


def generate_signals(df_a, df_b, vol_window, acum_window, umbral_z, ratio_dislocacion, hold_max):
    ind = indicators(df_a, df_b, vol_window, acum_window, umbral_z, ratio_dislocacion, hold_max)

    spread_acum = ind["spread_acum"]
    dislocacion_una_pata = ind["dislocacion_una_pata"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    spread_barato = (spread_acum < -umbral_z) & dislocacion_una_pata
    spread_caro = (spread_acum > umbral_z) & dislocacion_una_pata

    valid = spread_acum.notna()

    cruce_cero_arriba = (spread_acum >= 0) & (spread_acum.shift(1) < 0)
    cruce_cero_abajo = (spread_acum <= 0) & (spread_acum.shift(1) > 0)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    idx = df_a.index
    for i in range(n):
        if not bool(valid.iloc[i]):
            continue

        if posicion == 0:
            entra_largo = bool(spread_barato.iloc[i])
            entra_corto = bool(spread_caro.iloc[i])
            if entra_largo and not entra_corto:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif entra_corto and not entra_largo:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            sale_por_cruce = bool(cruce_cero_arriba.iloc[i])
            sale_por_tiempo = barras_en_posicion >= hold_max
            if sale_por_cruce or sale_por_tiempo:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            sale_por_cruce = bool(cruce_cero_abajo.iloc[i])
            sale_por_tiempo = barras_en_posicion >= hold_max
            if sale_por_cruce or sale_por_tiempo:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto