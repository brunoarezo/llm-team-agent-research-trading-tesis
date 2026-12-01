import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.5, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, hold_max):
    # df_a = eurusd, df_b = gbpusd
    ratio = df_a["close"] / df_b["close"]

    # Ventanas cerradas en la barra anterior: se calcula el rolling y se
    # desplaza una barra para que en t solo haya información hasta t-1.
    mediana_prev = ratio.rolling(ventana).median().shift(1)
    std_prev = ratio.rolling(ventana).std().shift(1)
    std_prev = std_prev.replace(0.0, np.nan)

    dist = (ratio - mediana_prev) / std_prev

    return pd.DataFrame(
        {
            "ratio": ratio,
            "mediana_prev": mediana_prev,
            "std_prev": std_prev,
            "dist": dist,
        }
    )


def generate_signals(df_a, df_b, ventana, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, hold_max)
    dist = ind["dist"]

    close_a = df_a["close"].reindex(dist.index)
    open_a = df_a["open"].reindex(dist.index)

    idx = dist.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1

    for i in range(n):
        d = dist.iloc[i]
        if pd.isna(d):
            continue

        ca = close_a.iloc[i]
        oa = open_a.iloc[i]
        if pd.isna(ca) or pd.isna(oa):
            continue

        if position == 0:
            confirm_estabiliza_arriba = ca > oa
            confirm_estabiliza_abajo = ca < oa

            if d <= -z_in and confirm_estabiliza_arriba:
                entradas_largo.iloc[i] = True
                position = 1
                entry_bar = i
            elif d >= z_in and confirm_estabiliza_abajo:
                entradas_corto.iloc[i] = True
                position = -1
                entry_bar = i

        elif position == 1:
            bars_held = i - entry_bar
            if abs(d) <= z_out or bars_held >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                entry_bar = -1

        elif position == -1:
            bars_held = i - entry_bar
            if abs(d) <= z_out or bars_held >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                entry_bar = -1

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto