import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.2, 1.5, "float"),
    "hold_max": (5, 80, "int"),
}


def _spread_z(df_a, df_b, ventana):
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    diff_spread = spread.diff()
    vol_diff = diff_spread.rolling(window=ventana, min_periods=ventana).std()

    denom = vol_diff * math.sqrt(ventana)
    z = (spread - media) / denom.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "log_a": log_a,
            "log_b": log_b,
            "spread": spread,
            "media_spread": media,
            "vol_diff_spread": vol_diff,
            "z": z,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    return _spread_z(df_a, df_b, ventana)


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = _spread_z(df_a, df_b, ventana)
    z = ind["z"]
    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    hold_max_int = int(hold_max)

    state = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if state == 0:
            if zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                state = 1
                barras_en_pos = 0
            elif zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                state = -1
                barras_en_pos = 0

        elif state == 1:
            barras_en_pos += 1
            if (zi > -umbral_salida) or (barras_en_pos >= hold_max_int):
                salidas_largo.iloc[i] = True
                state = 0
                barras_en_pos = 0

        elif state == -1:
            barras_en_pos += 1
            if (zi < umbral_salida) or (barras_en_pos >= hold_max_int):
                salidas_corto.iloc[i] = True
                state = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto