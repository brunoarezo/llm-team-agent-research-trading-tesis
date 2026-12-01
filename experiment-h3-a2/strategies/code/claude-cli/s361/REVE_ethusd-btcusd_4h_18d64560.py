import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 0.5, "float"),
    "hold_max": (6, 60, "int"),
    "vol_max": (1.5, 4.0, "float"),
}


def _spread_stats(df_a, df_b, n_z):
    close_a = df_a["close"]
    close_b = df_b["close"]
    s = np.log(close_a) - np.log(close_b)
    mu = s.rolling(n_z, min_periods=n_z).mean()
    sd = s.rolling(n_z, min_periods=n_z).std(ddof=0)
    z = (s - mu) / sd
    return s, mu, sd, z


def indicators(df_a, df_b, n_z, z_in, z_out, hold_max, vol_max):
    s, mu, sd, z = _spread_stats(df_a, df_b, n_z)

    ds = s.diff()
    vol_now = ds.rolling(n_z, min_periods=n_z).std(ddof=0)
    vol_med = vol_now.rolling(n_z, min_periods=n_z).median()
    vol_ratio = vol_now / vol_med

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["media"] = mu
    out["desviacion"] = sd
    out["z"] = z
    out["vol_now"] = vol_now
    out["vol_med"] = vol_med
    out["vol_ratio"] = vol_ratio
    out["vol_bloqueo"] = vol_ratio > vol_max
    return out


def generate_signals(df_a, df_b, n_z, z_in, z_out, hold_max, vol_max):
    ind = indicators(df_a, df_b, n_z, z_in, z_out, hold_max, vol_max)
    z = ind["z"]
    vol_bloqueo = ind["vol_bloqueo"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = z.notna() & vol_bloqueo.notna()

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    bloqueo_vals = vol_bloqueo.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            continue
        zi = z_vals[i]
        bloqueado = bool(bloqueo_vals[i])

        if estado == 1:
            barras_en_pos += 1
            if (zi >= -z_out) or (barras_en_pos >= hold_max):
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if (zi <= z_out) or (barras_en_pos >= hold_max):
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

        if estado == 0 and not bloqueado:
            if zi < -z_in:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif zi > z_in:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto