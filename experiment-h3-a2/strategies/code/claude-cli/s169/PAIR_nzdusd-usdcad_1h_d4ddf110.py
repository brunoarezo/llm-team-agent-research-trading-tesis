import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 300, "int"),
    "mult_filtro": (1.0, 3.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, mult_filtro):
    idx = df_a.index.intersection(df_b.index).sort_values()

    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    ventana_corta = max(5, ventana // 4)
    desviacion_corta = log_ratio.rolling(window=ventana_corta, min_periods=ventana_corta).std()

    z = (log_ratio - media) / desviacion
    filtro_ok = desviacion_corta <= (mult_filtro * desviacion)

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "desviacion": desviacion,
            "desviacion_corta": desviacion_corta,
            "z": z,
            "filtro_ok": filtro_ok,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, mult_filtro):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, mult_filtro)
    idx = ind.index
    n = len(idx)

    z_vals = ind["z"].to_numpy(copy=True)
    filtro_vals = ind["filtro_ok"].to_numpy(copy=True)
    valid = ~np.isnan(z_vals)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        if (not valid[i]) or (not filtro_vals[i]):
            if state == 1:
                bars_held += 1
                if bars_held >= hold_max:
                    salidas_largo[i] = True
                    state = 0
                    bars_held = 0
            elif state == -1:
                bars_held += 1
                if bars_held >= hold_max:
                    salidas_corto[i] = True
                    state = 0
                    bars_held = 0
            continue

        zi = z_vals[i]

        if state == 0:
            if zi < -umbral_entrada:
                entradas_largo[i] = True
                state = 1
                bars_held = 0
            elif zi > umbral_entrada:
                entradas_corto[i] = True
                state = -1
                bars_held = 0
        elif state == 1:
            bars_held += 1
            if (abs(zi) < umbral_salida) or (bars_held >= hold_max):
                salidas_largo[i] = True
                state = 0
                bars_held = 0
        elif state == -1:
            bars_held += 1
            if (abs(zi) < umbral_salida) or (bars_held >= hold_max):
                salidas_corto[i] = True
                state = 0
                bars_held = 0

    entradas_largo_s = pd.Series(entradas_largo, index=idx).reindex(df_a.index, fill_value=False)
    salidas_largo_s = pd.Series(salidas_largo, index=idx).reindex(df_a.index, fill_value=False)
    entradas_corto_s = pd.Series(entradas_corto, index=idx).reindex(df_a.index, fill_value=False)
    salidas_corto_s = pd.Series(salidas_corto, index=idx).reindex(df_a.index, fill_value=False)

    return entradas_largo_s, salidas_largo_s, entradas_corto_s, salidas_corto_s