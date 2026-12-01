import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_largo": (60, 400, "int"),
    "k_entrada": (1.0, 3.0, "float"),
    "j_momentum": (2, 20, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, n_largo, k_entrada, j_momentum, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    ratio = log_a - log_b

    media = ratio.rolling(n_largo, min_periods=n_largo).mean()
    desv = ratio.rolling(n_largo, min_periods=n_largo).std()

    d = ratio - media

    ret_a_j = log_a - log_a.shift(j_momentum)
    ret_b_j = log_b - log_b.shift(j_momentum)
    diff_momentum = ret_b_j - ret_a_j  # >0 si nzdusd subio mas que audusd

    umbral_sup = k_entrada * desv
    umbral_inf = -k_entrada * desv

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["d"] = d
    out["ret_a_j"] = ret_a_j
    out["ret_b_j"] = ret_b_j
    out["diff_momentum"] = diff_momentum
    out["umbral_sup"] = umbral_sup
    out["umbral_inf"] = umbral_inf
    return out


def generate_signals(df_a, df_b, n_largo, k_entrada, j_momentum, hold_max):
    ind = indicators(df_a, df_b, n_largo, k_entrada, j_momentum, hold_max)

    d = ind["d"]
    desv = ind["desv"]
    umbral_sup = ind["umbral_sup"]
    umbral_inf = ind["umbral_inf"]
    diff_momentum = ind["diff_momentum"]

    valido = d.notna() & desv.notna() & diff_momentum.notna() & (desv > 0)

    barato = valido & (d < umbral_inf) & (diff_momentum > 0)
    caro = valido & (d > umbral_sup) & (diff_momentum < 0)

    cerca_cero = d.abs() < (0.25 * desv)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 flat, 1 largo spread, -1 corto spread
    barras_en_posicion = 0

    idx = df_a.index
    barato_vals = barato.values
    caro_vals = caro.values
    cerca_vals = cerca_cero.reindex(idx).fillna(False).values
    valido_vals = valido.values

    for i in range(n):
        if posicion == 0:
            if valido_vals[i] and barato_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif valido_vals[i] and caro_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = bool(cerca_vals[i]) or (barras_en_posicion >= hold_max)
            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto