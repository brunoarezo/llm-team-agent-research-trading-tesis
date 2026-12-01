import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "beta_win": (30, 150, "int"),
    "z_win": (20, 120, "int"),
    "z_in": (1.2, 3.0, "float"),
    "move_win": (2, 12, "int"),
    "mult": (1.3, 3.0, "float"),
}


def indicators(df_a, df_b, beta_win, z_win, z_in, move_win, mult):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    cov_ab = log_a.rolling(beta_win).cov(log_b)
    var_b = log_b.rolling(beta_win).var()
    beta = cov_ab / var_b

    resid = log_a - beta * log_b

    mean_r = resid.rolling(z_win).mean()
    std_r = resid.rolling(z_win).std()
    z = (resid - mean_r) / std_r

    ret_a = log_a - log_a.shift(move_win)
    ret_b = log_b - log_b.shift(move_win)

    abs_ret_a = ret_a.abs()
    abs_ret_b = ret_b.abs()

    b_dominant = abs_ret_b > (mult * abs_ret_a)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["beta"] = beta
    out["resid"] = resid
    out["mean_r"] = mean_r
    out["std_r"] = std_r
    out["z"] = z
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["b_dominant"] = b_dominant

    return out


def generate_signals(df_a, df_b, beta_win, z_win, z_in, move_win, mult):
    ind = indicators(df_a, df_b, beta_win, z_win, z_in, move_win, mult)

    z = ind["z"]
    b_dominant = ind["b_dominant"]

    valid = z.notna() & b_dominant.notna()

    cheap = valid & (z < -z_in) & b_dominant
    expensive = valid & (z > z_in) & b_dominant

    close_cond = z.abs() < 0.4

    entradas_largo = cheap
    entradas_corto = expensive

    entradas_corto = entradas_corto & (~entradas_largo)

    salidas_largo = close_cond.fillna(False)
    salidas_corto = close_cond.fillna(False)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto