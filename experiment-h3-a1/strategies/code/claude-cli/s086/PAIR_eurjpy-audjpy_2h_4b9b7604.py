import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_largo": (60, 300, "int"),
    "n_corto": (5, 40, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "vol_max": (1.2, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _rebased_log(df, n_largo):
    close = df["close"]
    ref = close.shift(n_largo)
    rebased = np.log(close / ref)
    return rebased


def indicators(df_a, df_b, n_largo, n_corto, z_entrada, vol_max, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    reb_a = _rebased_log(df_a.loc[idx], n_largo)
    reb_b = _rebased_log(df_b.loc[idx], n_largo)

    spread = reb_a - reb_b

    media = spread.rolling(n_largo, min_periods=n_largo).mean()
    desv = spread.rolling(n_largo, min_periods=n_largo).std(ddof=0)
    desv_seguro = desv.replace(0.0, np.nan)

    z = (spread - media) / desv_seguro

    vol_corta = spread.rolling(n_corto, min_periods=n_corto).std(ddof=0)
    vol_mediana_larga = vol_corta.rolling(n_largo, min_periods=n_largo).median()
    ratio_vol = vol_corta / vol_mediana_larga.replace(0.0, np.nan)

    out = pd.DataFrame(index=idx)
    out["close_a"] = close_a
    out["close_b"] = close_b
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["vol_corta"] = vol_corta
    out["vol_mediana_larga"] = vol_mediana_larga
    out["ratio_vol"] = ratio_vol

    return out


def generate_signals(df_a, df_b, n_largo, n_corto, z_entrada, vol_max, hold_max):
    ind = indicators(df_a, df_b, n_largo, n_corto, z_entrada, vol_max, hold_max)
    idx = ind.index
    n = len(idx)

    z = ind["z"]
    ratio_vol = ind["ratio_vol"]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    ratio_vals = ratio_vol.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ri = ratio_vals[i]

        if np.isnan(zi):
            if en_largo:
                entradas_largo.iloc[i] = False
            if en_corto:
                entradas_corto.iloc[i] = False
            continue

        regimen_ok = (not np.isnan(ri)) and (ri <= vol_max)

        if en_largo:
            barras_en_pos += 1
            cruce_cero = zi >= 0.0
            tiempo_agotado = barras_en_pos >= hold_max
            if cruce_cero or tiempo_agotado:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            cruce_cero = zi <= 0.0
            tiempo_agotado = barras_en_pos >= hold_max
            if cruce_cero or tiempo_agotado:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if regimen_ok and zi <= -z_entrada:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif regimen_ok and zi >= z_entrada:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto