import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "k_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, k_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, k_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, k_stop, hold_max)
    z = ind["z"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_prev = z.shift(1)

    # Entrada largo del spread: z cruza hacia abajo el umbral -k desde dentro
    cond_entry_long = (z < -umbral_z) & (z_prev >= -umbral_z)
    # Entrada corto del spread: z cruza hacia arriba el umbral +k desde dentro
    cond_entry_short = (z > umbral_z) & (z_prev <= umbral_z)

    z_vals = z.values
    cond_long_vals = cond_entry_long.values
    cond_short_vals = cond_entry_short.values

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        zi_valid = not np.isnan(zi)

        if position == 0:
            if zi_valid and cond_long_vals[i]:
                entradas_largo_arr[i] = True
                position = 1
                bars_in_pos = 0
            elif zi_valid and cond_short_vals[i]:
                entradas_corto_arr[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            do_exit = False
            if zi_valid and zi >= 0:
                do_exit = True
            elif zi_valid and zi <= -k_stop:
                do_exit = True
            elif bars_in_pos >= hold_max:
                do_exit = True
            if do_exit:
                salidas_largo_arr[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            do_exit = False
            if zi_valid and zi <= 0:
                do_exit = True
            elif zi_valid and zi >= k_stop:
                do_exit = True
            elif bars_in_pos >= hold_max:
                do_exit = True
            if do_exit:
                salidas_corto_arr[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto