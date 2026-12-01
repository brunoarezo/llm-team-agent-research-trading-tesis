import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (40, 200, "int"),
    "entry_z": (0.5, 2.2, "float"),
    "exit_z": (0.05, 0.7, "float"),
    "hold_max": (20, 100, "int"),
}


def _alinear(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()
    return df_a.loc[idx], df_b.loc[idx]


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    a, b = _alinear(df_a, df_b)

    log_a = np.log(a["close"])
    log_b = np.log(b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desvest = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desvest

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desvest"] = desvest
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max)
    z = ind["z"]
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    estado = 0
    barras_en_pos = 0

    for i in range(len(z_vals)):
        zt = z_vals[i]
        if np.isnan(zt):
            continue

        if estado == 0:
            if zt < -entry_z:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif zt > entry_z:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if abs(zt) < exit_z or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if abs(zt) < exit_z or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto