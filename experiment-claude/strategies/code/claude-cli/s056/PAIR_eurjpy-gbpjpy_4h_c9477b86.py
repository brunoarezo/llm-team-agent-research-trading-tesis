import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (60, 400, "int"),
    "pct_bajo": (5.0, 30.0, "float"),
    "pct_alto": (70.0, 95.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread(df_a, df_b):
    return np.log(df_a["close"]) - np.log(df_b["close"])


def indicators(df_a, df_b, ventana, pct_bajo, pct_alto, hold_max):
    spread = _spread(df_a, df_b)

    min_periodos = max(5, ventana // 4)

    umbral_bajo = spread.rolling(ventana, min_periods=min_periodos).quantile(pct_bajo / 100.0)
    umbral_alto = spread.rolling(ventana, min_periods=min_periodos).quantile(pct_alto / 100.0)
    mediana = spread.rolling(ventana, min_periods=min_periodos).median()

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["umbral_bajo"] = umbral_bajo
    out["umbral_alto"] = umbral_alto
    out["mediana"] = mediana
    return out


def generate_signals(df_a, df_b, ventana, pct_bajo, pct_alto, hold_max):
    ind = indicators(df_a, df_b, ventana, pct_bajo, pct_alto, hold_max)
    spread = ind["spread"]
    umbral_bajo = ind["umbral_bajo"]
    umbral_alto = ind["umbral_alto"]
    mediana = ind["mediana"]

    n = len(spread)
    entradas_largo = pd.Series(False, index=spread.index)
    salidas_largo = pd.Series(False, index=spread.index)
    entradas_corto = pd.Series(False, index=spread.index)
    salidas_corto = pd.Series(False, index=spread.index)

    valido = umbral_bajo.notna() & umbral_alto.notna() & mediana.notna() & spread.notna()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    spread_v = spread.values
    umbral_bajo_v = umbral_bajo.values
    umbral_alto_v = umbral_alto.values
    mediana_v = mediana.values
    valido_v = valido.values

    for i in range(n):
        if not valido_v[i]:
            continue

        s = spread_v[i]

        if posicion == 0:
            if s < umbral_bajo_v[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif s > umbral_alto_v[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if s > mediana_v[i] or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if s < mediana_v[i] or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto