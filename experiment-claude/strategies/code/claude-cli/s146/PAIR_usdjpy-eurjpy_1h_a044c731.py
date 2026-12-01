import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (24, 300, "int"),
    "disp_win": (100, 300, "int"),
}


def _log_ratio(df_a, df_b):
    return np.log(df_a["close"] / df_b["close"])


def indicators(df_a, df_b, z_win, z_entrada, z_salida, hold_max, disp_win):
    log_ratio = _log_ratio(df_a, df_b)

    media = log_ratio.rolling(window=z_win, min_periods=z_win).mean()
    desv = log_ratio.rolling(window=z_win, min_periods=z_win).std()

    z_score = (log_ratio - media) / desv

    # Mediana histórica (solo pasado, sin centrar) de la desviación típica
    # de las últimas disp_win barras: filtro de expansión de dispersión.
    desv_mediana = desv.rolling(window=disp_win, min_periods=disp_win).median()
    dispersion_expandida = desv > desv_mediana

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "desv": desv,
            "z_score": z_score,
            "desv_mediana": desv_mediana,
            "dispersion_expandida": dispersion_expandida,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, z_win, z_entrada, z_salida, hold_max, disp_win):
    ind = indicators(df_a, df_b, z_win, z_entrada, z_salida, hold_max, disp_win)

    z = ind["z_score"]
    disp_ok = ind["dispersion_expandida"].fillna(False)

    valid = z.notna()

    cond_barato = valid & disp_ok & (z < -z_entrada)
    cond_caro = valid & disp_ok & (z > z_entrada)

    # Umbral de salida por reversión hacia cero (independiente de la dispersión)
    cond_reversion = valid & (z.abs() < z_salida)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values
    cond_barato_vals = cond_barato.values
    cond_caro_vals = cond_caro.values
    cond_reversion_vals = cond_reversion.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            continue

        if posicion == 0:
            if cond_barato_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif cond_caro_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if cond_reversion_vals[i] or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if cond_reversion_vals[i] or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto