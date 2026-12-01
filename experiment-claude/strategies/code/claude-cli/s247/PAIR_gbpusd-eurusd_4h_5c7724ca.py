import pandas as pd
import numpy as np

PARAM_SPACE = {
    "beta_n": (20, 120, "int"),
    "ma_n": (100, 400, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.2, 1.5, "float"),
    "ratio_vol": (1.1, 2.5, "float"),
}


def _residual(df_a, df_b, beta_n):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    cov = log_b.rolling(beta_n).cov(log_a)
    var = log_a.rolling(beta_n).var()
    beta = cov / var

    residual = log_b - beta * log_a
    return residual, beta


def indicators(df_a, df_b, beta_n, ma_n, z_in, z_out, ratio_vol):
    residual, beta = _residual(df_a, df_b, beta_n)

    media = residual.rolling(ma_n).mean()
    std_larga = residual.rolling(ma_n).std()
    std_reciente = residual.rolling(20).std()

    z = (residual - media) / std_larga

    regimen_ok = std_reciente < (ratio_vol * std_larga)

    out = pd.DataFrame(index=df_a.index)
    out["beta"] = beta
    out["residual"] = residual
    out["media"] = media
    out["std_larga"] = std_larga
    out["std_reciente"] = std_reciente
    out["z"] = z
    out["regimen_ok"] = regimen_ok
    return out


def generate_signals(df_a, df_b, beta_n, ma_n, z_in, z_out, ratio_vol):
    ind = indicators(df_a, df_b, beta_n, ma_n, z_in, z_out, ratio_vol)

    z = ind["z"]
    regimen_ok = ind["regimen_ok"].fillna(False)
    valido = z.notna() & ind["media"].notna() & ind["std_larga"].notna()

    entradas_largo = valido & regimen_ok & (z < -z_in)
    entradas_corto = valido & regimen_ok & (z > z_in)

    ruptura = valido & (~regimen_ok)

    salidas_largo = valido & ((z.abs() < z_out) | ruptura)
    salidas_corto = salidas_largo.copy()

    entradas_largo = entradas_largo & ~entradas_corto
    entradas_corto = entradas_corto & ~entradas_largo

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto