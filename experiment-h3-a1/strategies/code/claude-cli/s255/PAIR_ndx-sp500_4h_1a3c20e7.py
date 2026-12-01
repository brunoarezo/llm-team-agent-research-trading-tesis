import pandas as pd
import numpy as np
import math

# Convención de instrumentos: df_a = ndx, df_b = sp500
PARAM_SPACE = {
    "ventana": (60, 300, "int"),      # nº de barras (4h) para mediana y percentiles empíricos
    "p_bajo": (5.0, 35.0, "float"),   # percentil bajo (en %) para considerar el spread "barato"
    "p_alto": (65.0, 95.0, "float"),  # percentil alto (en %) para considerar el spread "caro"
    "hold_max": (5, 80, "int"),       # nº máximo de barras en posición antes de forzar salida
}


def indicators(df_a, df_b, ventana, p_bajo, p_alto, hold_max):
    ratio = np.log(df_a["close"]) - np.log(df_b["close"])

    mediana = ratio.rolling(window=ventana, min_periods=ventana).median()
    pctl_bajo = ratio.rolling(window=ventana, min_periods=ventana).quantile(p_bajo / 100.0)
    pctl_alto = ratio.rolling(window=ventana, min_periods=ventana).quantile(p_alto / 100.0)

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "mediana": mediana,
            "pctl_bajo": pctl_bajo,
            "pctl_alto": pctl_alto,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, p_bajo, p_alto, hold_max):
    ind = indicators(df_a, df_b, ventana, p_bajo, p_alto, hold_max)

    idx = ind.index
    n = len(idx)

    # Listas nuevas de Python: evita cualquier vista/array de pandas de solo lectura.
    ratio_list = ind["ratio"].tolist()
    mediana_list = ind["mediana"].tolist()
    pctl_bajo_list = ind["pctl_bajo"].tolist()
    pctl_alto_list = ind["pctl_alto"].tolist()

    entradas_largo = [False] * n
    salidas_largo = [False] * n
    entradas_corto = [False] * n
    salidas_corto = [False] * n

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        r = ratio_list[i]
        m = mediana_list[i]
        pb = pctl_bajo_list[i]
        pa = pctl_alto_list[i]

        if math.isnan(r) or math.isnan(m) or math.isnan(pb) or math.isnan(pa):
            continue

        exited_this_bar = False

        if position == 1:
            bars_in_pos += 1
            if r >= m or bars_in_pos >= hold_max:
                salidas_largo[i] = True
                position = 0
                bars_in_pos = 0
                exited_this_bar = True
        elif position == -1:
            bars_in_pos += 1
            if r <= m or bars_in_pos >= hold_max:
                salidas_corto[i] = True
                position = 0
                bars_in_pos = 0
                exited_this_bar = True

        if position == 0 and not exited_this_bar and pb < pa:
            if r < pb:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif r > pa:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, dtype=bool)
    salidas_largo = pd.Series(salidas_largo, index=idx, dtype=bool)
    entradas_corto = pd.Series(entradas_corto, index=idx, dtype=bool)
    salidas_corto = pd.Series(salidas_corto, index=idx, dtype=bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto