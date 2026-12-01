import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 150, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "asym_mult": (1.2, 4.0, "float"),
    "n_hold": (4, 40, "int"),
    "z_stop": (2.0, 5.0, "float"),
}


def indicators(df_a, df_b, ventana, z_entrada, asym_mult, n_hold, z_stop):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media_spread = spread.rolling(ventana, min_periods=ventana).mean()
    sigma_spread = spread.rolling(ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media_spread) / sigma_spread

    ret_a = log_a.diff()
    ret_b = log_b.diff()
    abs_a = ret_a.abs()
    abs_b = ret_b.abs()

    ratio_ab = abs_a / abs_b
    ratio_ba = abs_b / abs_a
    asimetria = pd.concat([ratio_ab, ratio_ba], axis=1).max(axis=1)

    df_ind = pd.DataFrame(
        {
            "spread": spread,
            "media_spread": media_spread,
            "sigma_spread": sigma_spread,
            "z": z,
            "ret_a": ret_a,
            "ret_b": ret_b,
            "asimetria": asimetria,
        },
        index=spread.index,
    )
    return df_ind


def generate_signals(df_a, df_b, ventana, z_entrada, asym_mult, n_hold, z_stop):
    ind = indicators(df_a, df_b, ventana, z_entrada, asym_mult, n_hold, z_stop)
    idx = ind.index
    z_vals = ind["z"].values
    asim_vals = ind["asimetria"].values
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_out = 0.3  # umbral fijo de cierre por reversion hacia el centro

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ai = asim_vals[i]
        zi_valid = not np.isnan(zi)
        ai_valid = not np.isnan(ai)

        if posicion == 0:
            if zi_valid and ai_valid and ai >= asym_mult:
                if zi < -z_entrada:
                    entradas_largo[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > z_entrada:
                    entradas_corto[i] = True
                    posicion = -1
                    barras_en_pos = 0

        elif posicion == 1:
            barras_en_pos += 1
            salir = False
            if zi_valid and (abs(zi) < z_out or zi < -z_stop):
                salir = True
            if barras_en_pos >= n_hold:
                salir = True
            if salir:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            salir = False
            if zi_valid and (abs(zi) < z_out or zi > z_stop):
                salir = True
            if barras_en_pos >= n_hold:
                salir = True
            if salir:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto