import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 4.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "min_dislocacion": (0.1, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, z_window, z_entry, z_exit, min_dislocacion, hold_max):
    spread = df_a["close"] - df_b["close"]
    media = spread.rolling(window=z_window, min_periods=z_window).mean()
    std = spread.rolling(window=z_window, min_periods=z_window).std()
    std_safe = std.replace(0, np.nan)
    zscore = (spread - media) / std_safe
    desviacion_abs = (spread - media).abs()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["std"] = std
    out["zscore"] = zscore
    out["desviacion_abs"] = desviacion_abs
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, min_dislocacion, hold_max):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, min_dislocacion, hold_max)
    zscore = ind["zscore"]
    desviacion_abs = ind["desviacion_abs"]

    valido = zscore.notna()

    condicion_barato = (zscore <= -z_entry) & (desviacion_abs > min_dislocacion) & valido
    condicion_caro = (zscore >= z_entry) & (desviacion_abs > min_dislocacion) & valido
    condicion_vuelta = (zscore.abs() <= z_exit) & valido

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    zscore_vals = zscore.values
    barato_vals = condicion_barato.values
    caro_vals = condicion_caro.values
    vuelta_vals = condicion_vuelta.values
    valido_vals = valido.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    entradas_largo_vals = np.zeros(n, dtype=bool)
    salidas_largo_vals = np.zeros(n, dtype=bool)
    entradas_corto_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valido_vals[i]:
            continue

        if posicion == 0:
            if barato_vals[i]:
                posicion = 1
                barras_en_posicion = 0
                entradas_largo_vals[i] = True
            elif caro_vals[i]:
                posicion = -1
                barras_en_posicion = 0
                entradas_corto_vals[i] = True
        else:
            barras_en_posicion += 1
            salir_por_reversion = vuelta_vals[i]
            salir_por_tiempo = barras_en_posicion >= hold_max

            if posicion == 1 and (salir_por_reversion or salir_por_tiempo):
                salidas_largo_vals[i] = True
                posicion = 0
                barras_en_posicion = 0
            elif posicion == -1 and (salir_por_reversion or salir_por_tiempo):
                salidas_corto_vals[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_vals, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo_vals, index=df_a.index)
    entradas_corto = pd.Series(entradas_corto_vals, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_vals, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto