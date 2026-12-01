import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (60, 400, "int"),
    "banda_usd": (0.8, 4.0, "float"),
    "banda_salida_usd": (0.1, 1.5, "float"),
    "max_hold": (30, 250, "int"),
}


def indicators(df_a, df_b, ventana, banda_usd, banda_salida_usd, max_hold):
    d = df_a["close"] - df_b["close"]
    m = d.rolling(window=ventana, min_periods=ventana).mean()

    banda_entrada_superior = m + banda_usd
    banda_entrada_inferior = m - banda_usd
    banda_salida_superior = m + banda_salida_usd
    banda_salida_inferior = m - banda_salida_usd

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = d
    out["media"] = m
    out["banda_entrada_superior"] = banda_entrada_superior
    out["banda_entrada_inferior"] = banda_entrada_inferior
    out["banda_salida_superior"] = banda_salida_superior
    out["banda_salida_inferior"] = banda_salida_inferior
    return out


def generate_signals(df_a, df_b, ventana, banda_usd, banda_salida_usd, max_hold):
    ind = indicators(df_a, df_b, ventana, banda_usd, banda_salida_usd, max_hold)

    d = ind["spread"]
    m = ind["media"]
    valid = m.notna()

    barato = valid & (d <= ind["banda_entrada_inferior"])
    caro = valid & (d >= ind["banda_entrada_superior"])

    n = len(d)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    d_vals = d.values
    m_vals = m.values
    valid_vals = valid.values
    banda_sal_sup = ind["banda_salida_superior"].values
    banda_sal_inf = ind["banda_salida_inferior"].values
    barato_vals = barato.values
    caro_vals = caro.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        if not valid_vals[i]:
            continue

        if posicion == 1:
            barras_en_posicion += 1
            if d_vals[i] >= banda_sal_inf[i] or barras_en_posicion >= max_hold:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if d_vals[i] <= banda_sal_sup[i] or barras_en_posicion >= max_hold:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

        if posicion == 0:
            if barato_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif caro_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto