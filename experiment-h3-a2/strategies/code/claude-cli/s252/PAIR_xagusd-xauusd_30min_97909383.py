import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_sum": (4, 40, "int"),
    "lookback": (20, 200, "int"),
    "beta_fija": (0.3, 3.0, "float"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
}


def indicators(df_a, df_b, n_sum, lookback, beta_fija, z_entry, z_exit):
    # df_a = xagusd, df_b = xauusd (según orden de instrumentos declarado)
    close_ag = df_a["close"]
    close_au = df_b["close"]

    r_ag = np.log(close_ag / close_ag.shift(1))
    r_au = np.log(close_au / close_au.shift(1))

    spread_ret = r_ag - beta_fija * r_au

    d = spread_ret.rolling(window=n_sum, min_periods=n_sum).sum()
    vol = spread_ret.rolling(window=lookback, min_periods=lookback).std()

    denom = vol * np.sqrt(n_sum)
    z = d / denom.replace(0.0, np.nan)

    out = pd.DataFrame(index=close_ag.index)
    out["r_ag"] = r_ag
    out["r_au"] = r_au
    out["spread_ret"] = spread_ret
    out["d"] = d
    out["vol"] = vol
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_sum, lookback, beta_fija, z_entry, z_exit):
    ind = indicators(df_a, df_b, n_sum, lookback, beta_fija, z_entry, z_exit)

    d = ind["d"]
    z = ind["z"]

    valid = z.notna() & d.notna()

    sign_d = np.sign(d)
    sign_prev = sign_d.shift(1)
    sign_flip = valid & sign_prev.notna() & (sign_d != sign_prev) & (sign_d != 0)

    entradas_largo = valid & (z < -z_entry)
    entradas_corto = valid & (z > z_entry)

    # Exclusividad estricta entre señales de entrada
    entradas_largo = entradas_largo & ~entradas_corto

    salidas_comunes = valid & ((z.abs() < z_exit) | sign_flip)

    salidas_largo = salidas_comunes.copy()
    salidas_corto = salidas_comunes.copy()

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto