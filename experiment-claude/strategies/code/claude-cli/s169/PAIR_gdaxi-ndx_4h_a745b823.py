import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r = (log_a - log_b).reindex(df_a.index)

    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (r - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["z"]
    idx = df_a.index
    n = len(idx)

    z_prev = z.shift(1)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    z_prev_vals = z_prev.values

    cross_down_entry = (z_prev_vals >= -umbral_entrada) & (z_vals < -umbral_entrada)
    cross_up_entry = (z_prev_vals <= umbral_entrada) & (z_vals > umbral_entrada)

    valid = ~np.isnan(z_vals) & ~np.isnan(z_prev_vals)
    cross_down_entry = cross_down_entry & valid
    cross_up_entry = cross_up_entry & valid

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]

        if position == 1:
            bars_in_pos += 1
            salir_por_z = (not np.isnan(zi)) and (zi >= -umbral_salida)
            salir_por_tiempo = bars_in_pos >= hold_max
            if salir_por_z or salir_por_tiempo:
                salidas_largo_arr[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            salir_por_z = (not np.isnan(zi)) and (zi <= umbral_salida)
            salir_por_tiempo = bars_in_pos >= hold_max
            if salir_por_z or salir_por_tiempo:
                salidas_corto_arr[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if cross_down_entry[i]:
                entradas_largo_arr[i] = True
                position = 1
                bars_in_pos = 0
            elif cross_up_entry[i]:
                entradas_corto_arr[i] = True
                position = -1
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto