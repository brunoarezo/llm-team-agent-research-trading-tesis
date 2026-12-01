import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_window": (60, 250, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.2, "float"),
    "hold_max": (12, 80, "int"),
}


def _common_z(df_a, df_b, z_window):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]
    r = np.log(close_a) - np.log(close_b)
    media = r.rolling(z_window, min_periods=z_window).mean()
    desv = r.rolling(z_window, min_periods=z_window).std()
    z = (r - media) / desv
    return idx, r, media, desv, z


def indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max):
    idx, r, media, desv, z = _common_z(df_a, df_b, z_window)
    out = pd.DataFrame(index=idx)
    out["log_ratio"] = r
    out["media_ratio"] = media
    out["desv_ratio"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, hold_max):
    idx, r, media, desv, z = _common_z(df_a, df_b, z_window)
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_posicion = 0

    for i in range(n):
        zv = z_vals[i]

        if np.isnan(zv):
            if posicion == 1:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
            elif posicion == -1:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
            continue

        if posicion == 0:
            if zv < -z_entry:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 1
            elif zv > z_entry:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 1
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zv) < z_exit or zv > z_entry or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zv) < z_exit or zv < -z_entry or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto