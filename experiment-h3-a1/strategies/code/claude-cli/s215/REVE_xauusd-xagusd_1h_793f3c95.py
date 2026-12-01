import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "acum_n": (3, 30, "int"),
    "z_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "deriva_n": (3, 30, "int"),
}


def indicators(df_a, df_b, vol_n, acum_n, z_n, z_entrada, deriva_n):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r_a = np.log(close_a) - np.log(close_a.shift(1))
    r_b = np.log(close_b) - np.log(close_b.shift(1))

    std_a = r_a.rolling(vol_n).std()
    std_b = r_b.rolling(vol_n).std()

    r_a_norm = r_a / std_a.replace(0, np.nan)
    r_b_norm = r_b / std_b.replace(0, np.nan)

    r_diff = r_a_norm - r_b_norm
    d = r_diff.rolling(acum_n).sum()

    d_mean = d.rolling(z_n).mean()
    d_std = d.rolling(z_n).std()
    z = (d - d_mean) / d_std.replace(0, np.nan)

    z_prev = z.shift(deriva_n)

    out = pd.DataFrame(index=df_a.index)
    out["r_a_norm"] = r_a_norm
    out["r_b_norm"] = r_b_norm
    out["r_diff"] = r_diff
    out["d"] = d
    out["d_mean"] = d_mean
    out["d_std"] = d_std
    out["z"] = z
    out["z_prev"] = z_prev
    return out


def generate_signals(df_a, df_b, vol_n, acum_n, z_n, z_entrada, deriva_n):
    ind = indicators(df_a, df_b, vol_n, acum_n, z_n, z_entrada, deriva_n)
    idx = df_a.index
    n = len(idx)

    z_vals = ind["z"].to_numpy()
    zprev_vals = ind["z_prev"].to_numpy()

    z_salida = 0.5
    hold_max = 90

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        zpi = zprev_vals[i]

        if position != 0:
            bars_in_pos += 1
            exit_now = False
            if not np.isnan(zi) and abs(zi) < z_salida:
                exit_now = True
            if bars_in_pos >= hold_max:
                exit_now = True
            if exit_now:
                if position == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                position = 0
                bars_in_pos = 0
                continue

        if position == 0 and not np.isnan(zi) and not np.isnan(zpi):
            en_banda_previa = (zpi > -z_entrada) and (zpi < z_entrada)
            if en_banda_previa and zi < -z_entrada:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif en_banda_previa and zi > z_entrada:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto