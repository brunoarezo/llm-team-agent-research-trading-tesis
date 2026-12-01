import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_largo": (200, 600, "int"),
    "shock_n": (2, 12, "int"),
    "shock_mult": (1.0, 4.0, "float"),
    "entry_z": (1.0, 3.5, "float"),
    "exit_z": (0.1, 1.5, "float"),
}


def _ratio_stats(df_a, df_b, lookback_largo):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    ratio = log_a - log_b
    media = ratio.rolling(lookback_largo, min_periods=lookback_largo).mean()
    std = ratio.rolling(lookback_largo, min_periods=lookback_largo).std()
    z = (ratio - media) / std
    return ratio, media, std, z


def indicators(df_a, df_b, lookback_largo, shock_n, shock_mult, entry_z, exit_z):
    ratio, media, std, z = _ratio_stats(df_a, df_b, lookback_largo)

    ret_b = df_b["close"].pct_change()
    std_ret_b = ret_b.rolling(lookback_largo, min_periods=lookback_largo).std()
    shock_ret_b = df_b["close"].pct_change(periods=shock_n)
    shock_score = shock_ret_b / (std_ret_b * math.sqrt(shock_n))

    shock_valido = shock_score.abs() > shock_mult

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media_larga"] = media
    out["desv_larga"] = std
    out["z"] = z
    out["ret_shock_xagusd"] = shock_ret_b
    out["std_ret_xagusd"] = std_ret_b
    out["shock_score"] = shock_score
    out["shock_valido"] = shock_valido
    return out


def generate_signals(df_a, df_b, lookback_largo, shock_n, shock_mult, entry_z, exit_z):
    ind = indicators(df_a, df_b, lookback_largo, shock_n, shock_mult, entry_z, exit_z)
    z = ind["z"]
    shock_valido = ind["shock_valido"].fillna(False)
    shock_score = ind["shock_score"]

    valido = z.notna() & shock_valido & shock_score.notna()

    # shock alcista de la plata (xagusd sube fuerte) -> spread barato -> largo spread
    shock_alcista_plata = valido & (shock_score > 0)
    # shock bajista de la plata (xagusd cae fuerte) -> spread caro -> corto spread
    shock_bajista_plata = valido & (shock_score < 0)

    entradas_largo = shock_alcista_plata & (z < -entry_z)
    entradas_corto = shock_bajista_plata & (z > entry_z)

    # Exclusividad estricta entre señales de entrada
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    z_valido = z.fillna(0.0)
    salidas_largo = z.notna() & (z_valido >= -exit_z)
    salidas_corto = z.notna() & (z_valido <= exit_z)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto