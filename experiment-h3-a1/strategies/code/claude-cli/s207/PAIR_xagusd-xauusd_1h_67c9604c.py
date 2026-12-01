import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_corta": (3, 20, "int"),
    "ventana_larga": (30, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana_corta, ventana_larga, umbral_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r_a = np.log(close_a / close_a.shift(ventana_corta))
    r_b = np.log(close_b / close_b.shift(ventana_corta))

    d = r_a - r_b
    d_std = d.rolling(ventana_larga).std()
    d_norm = d / d_std

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d"] = d
    out["d_std"] = d_std
    out["d_norm"] = d_norm
    return out


def generate_signals(df_a, df_b, ventana_corta, ventana_larga, umbral_z, hold_max):
    ind = indicators(df_a, df_b, ventana_corta, ventana_larga, umbral_z, hold_max)
    d_norm = ind["d_norm"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = d_norm.notna()
    d_vals = d_norm.values
    valid_vals = valid.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    prev_d = np.nan

    for i in range(n):
        if not valid_vals[i]:
            prev_d = d_vals[i]
            continue

        current_d = d_vals[i]

        if position == 0:
            if current_d < -umbral_z:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif current_d > umbral_z:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            cross_zero = False
            if not np.isnan(prev_d):
                if position == 1 and (prev_d < 0 and current_d >= 0):
                    cross_zero = True
                elif position == -1 and (prev_d > 0 and current_d <= 0):
                    cross_zero = True

            timed_out = bars_in_pos >= hold_max

            if cross_zero or timed_out:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

        prev_d = current_d

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto