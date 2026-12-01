import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_barras": (5, 30, "int"),
    "z_len": (60, 250, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "hold_max": (5, 30, "int"),
}


def _calc_d(df_a, df_b, n_barras):
    close_a = df_a["close"]
    close_b = df_b["close"]
    r1 = np.log(close_a / close_a.shift(n_barras))
    r2 = np.log(close_b / close_b.shift(n_barras))
    d = r1 - r2
    return d


def indicators(df_a, df_b, n_barras, z_len, umbral_z, umbral_salida, hold_max):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    d = _calc_d(df_a, df_b, n_barras)
    media = d.rolling(z_len).mean()
    desv = d.rolling(z_len).std()
    z = (d - media) / desv

    out = pd.DataFrame(index=idx)
    out["r1"] = np.log(df_a["close"] / df_a["close"].shift(n_barras))
    out["r2"] = np.log(df_b["close"] / df_b["close"].shift(n_barras))
    out["d"] = d
    out["media_d"] = media
    out["desv_d"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_barras, z_len, umbral_z, umbral_salida, hold_max):
    idx = df_a.index.intersection(df_b.index)

    ind = indicators(df_a, df_b, n_barras, z_len, umbral_z, umbral_salida, hold_max)
    z = ind["z"]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    valid = ~np.isnan(z_vals)

    for i in range(len(idx)):
        if not valid[i]:
            continue

        zv = z_vals[i]

        if posicion == 0:
            if zv < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zv > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = (abs(zv) <= umbral_salida) or (barras_en_pos >= hold_max)
            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto