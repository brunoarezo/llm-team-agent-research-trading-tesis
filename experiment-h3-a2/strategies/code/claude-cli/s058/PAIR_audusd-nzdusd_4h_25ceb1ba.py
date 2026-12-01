import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "k_entrada": (1.0, 3.0, "float"),
    "k_salida": (0.1, 1.5, "float"),
    "vol_max": (1.2, 4.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, n_z, k_entrada, k_salida, vol_max, hold_max):
    n_z = int(n_z)

    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=n_z, min_periods=n_z).mean()
    desv = log_ratio.rolling(window=n_z, min_periods=n_z).std()

    zscore = (log_ratio - media) / desv.replace(0.0, np.nan)

    mediana_desv = desv.rolling(window=250, min_periods=50).median()
    vol_ratio = desv / mediana_desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["mediana_desv"] = mediana_desv
    out["vol_ratio"] = vol_ratio

    return out


def generate_signals(df_a, df_b, n_z, k_entrada, k_salida, vol_max, hold_max):
    hold_max = int(hold_max)

    ind = indicators(df_a, df_b, n_z, k_entrada, k_salida, vol_max, hold_max)
    z = ind["zscore"]
    vol_ratio = ind["vol_ratio"]

    valid = z.notna() & vol_ratio.notna()
    vol_ok = valid & (vol_ratio <= vol_max)

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    vol_ok_vals = vol_ok.values
    valid_vals = valid.values

    posicion = 0  # 0 = plana, 1 = largo el spread, -1 = corto el spread
    barras_en_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            # sin datos suficientes: si estábamos en posición, la mantenemos
            # (no se puede evaluar salida sin z), simplemente avanzamos.
            if posicion != 0:
                barras_en_pos += 1
            continue

        zi = z_vals[i]

        if posicion == 0:
            if vol_ok_vals[i] and zi <= -k_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif vol_ok_vals[i] and zi >= k_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salir = (zi >= 0.0) or (zi <= -k_entrada - k_salida) or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = (zi <= 0.0) or (zi >= k_entrada + k_salida) or (barras_en_pos >= hold_max)
            if salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto