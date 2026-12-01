import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (60, 400, "int"),
    "p_bajo": (5.0, 25.0, "float"),
    "p_alto": (75.0, 95.0, "float"),
    "hold_max": (10, 96, "int"),
}


def indicators(df_a, df_b, ventana, p_bajo, p_alto, hold_max):
    r = df_a["close"] / df_b["close"]

    pct_bajo = r.rolling(window=ventana, min_periods=ventana).quantile(p_bajo / 100.0)
    pct_alto = r.rolling(window=ventana, min_periods=ventana).quantile(p_alto / 100.0)
    mediana = r.rolling(window=ventana, min_periods=ventana).median()

    r_prev = r.shift(1)

    barato = (r < pct_bajo) & (r > r_prev)
    caro = (r > pct_alto) & (r < r_prev)

    df = pd.DataFrame(
        {
            "r": r,
            "r_prev": r_prev,
            "pct_bajo": pct_bajo,
            "pct_alto": pct_alto,
            "mediana": mediana,
            "barato": barato,
            "caro": caro,
        },
        index=df_a.index,
    )
    return df


def generate_signals(df_a, df_b, ventana, p_bajo, p_alto, hold_max):
    ind = indicators(df_a, df_b, ventana, p_bajo, p_alto, hold_max)
    r = ind["r"]
    mediana = ind["mediana"]
    barato = ind["barato"].fillna(False)
    caro = ind["caro"].fillna(False)

    n = len(r)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    r_vals = r.values
    mediana_vals = mediana.values
    barato_vals = barato.values
    caro_vals = caro.values

    for i in range(n):
        if np.isnan(r_vals[i]) or np.isnan(mediana_vals[i]):
            continue

        if posicion == 0:
            if barato_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif caro_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            cruce_mediana = r_vals[i] >= mediana_vals[i]
            if cruce_mediana or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            cruce_mediana = r_vals[i] <= mediana_vals[i]
            if cruce_mediana or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto