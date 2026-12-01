import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.2, 1.2, "float"),
    "disloc_n": (2, 12, "int"),
    "asim_mult": (1.2, 4.0, "float"),
}


def _spread_z(df_a, df_b, lookback):
    s = np.log(df_a["close"]) - np.log(df_b["close"])
    media = s.rolling(lookback).mean()
    sigma = s.rolling(lookback).std(ddof=0)
    z = (s - media) / sigma
    return s, media, sigma, z


def indicators(df_a, df_b, lookback, entry_z, exit_z, disloc_n, asim_mult):
    s, media, sigma, z = _spread_z(df_a, df_b, lookback)

    ret_a = df_a["close"].pct_change()
    ret_b = df_b["close"].pct_change()

    mov_a = ret_a.rolling(disloc_n).sum().abs()
    mov_b = ret_b.rolling(disloc_n).sum().abs()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["mov_a"] = mov_a
    out["mov_b"] = mov_b
    out["asim_ratio_b_vs_a"] = mov_b / mov_a.replace(0, np.nan)
    out["asim_ratio_a_vs_b"] = mov_a / mov_b.replace(0, np.nan)
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, disloc_n, asim_mult):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, disloc_n, asim_mult)
    z = ind["z"]

    # Spread barato: z < -entry_z, y el movimiento reciente lo domina audjpy (df_b)
    # respecto a eurjpy (df_a) -> desapalancamiento idiosincrasico del carry.
    barato_asim = ind["mov_b"] >= (asim_mult * ind["mov_a"])
    caro_asim = ind["mov_a"] >= (asim_mult * ind["mov_b"])

    cond_barato = (z < -entry_z) & barato_asim
    cond_caro = (z > entry_z) & caro_asim

    valid = z.notna() & ind["mov_a"].notna() & ind["mov_b"].notna()

    entradas_largo = (cond_barato & valid).fillna(False)
    entradas_corto = (cond_caro & valid).fillna(False)

    # Nunca ambas a la vez (son mutuamente excluyentes por construccion: z no
    # puede ser simultaneamente < -entry_z y > entry_z), pero por seguridad
    # se resuelve cualquier solape descartando ambas.
    solape = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~solape
    entradas_corto = entradas_corto & ~solape

    salida_por_reversion = z.abs() < exit_z
    salidas_largo = salida_por_reversion.fillna(False)
    salidas_corto = salida_por_reversion.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto