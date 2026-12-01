import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_corto": (3, 20, "int"),
    "vol_largo": (30, 100, "int"),
    "ratio_compresion": (0.4, 0.95, "float"),
    "donchian_n": (10, 50, "int"),
    "salida_n": (5, 25, "int"),
}


def indicators(df, vol_corto, vol_largo, ratio_compresion, donchian_n, salida_n):
    close = df["close"]
    returns = close.pct_change()

    std_corto = returns.rolling(vol_corto).std()
    std_largo = returns.rolling(vol_largo).std()
    ratio_vol = std_corto / std_largo

    # Compresión evaluada en la barra ANTERIOR (sin usar la barra actual)
    ratio_vol_prev = ratio_vol.shift(1)
    compresion_previa = ratio_vol_prev < ratio_compresion

    # Ruptura: close actual vs máximo de los donchian_n CIERRES anteriores
    # (excluye la barra actual para no mirar información futura/propia)
    max_cierres_prev = close.shift(1).rolling(donchian_n).max()

    media_salida = close.rolling(salida_n).mean()

    out = pd.DataFrame(index=df.index)
    out["ratio_vol"] = ratio_vol
    out["ratio_vol_prev"] = ratio_vol_prev
    out["max_cierres_prev"] = max_cierres_prev
    out["media_salida"] = media_salida
    out["compresion_previa"] = compresion_previa.astype(float)
    return out


def generate_signals(df, vol_corto, vol_largo, ratio_compresion, donchian_n, salida_n):
    close = df["close"]
    ind = indicators(df, vol_corto, vol_largo, ratio_compresion, donchian_n, salida_n)

    compresion_previa = ind["compresion_previa"] > 0.5
    ruptura_confirmada = close > ind["max_cierres_prev"]

    entries = (compresion_previa & ruptura_confirmada).fillna(False)

    # Nivel de ruptura que originó la entrada: el máximo de cierres previos
    # vigente en el momento de cada entrada
    nivel_ruptura = ind["max_cierres_prev"].where(entries).ffill()

    salida_media = close < ind["media_salida"]
    salida_quiebre_fallido = close < nivel_ruptura

    exits = (salida_media | salida_quiebre_fallido).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits