import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "barras_noche": (3, 10, "int"),
    "umbral_caida": (0.3, 2.5, "float"),
    "vol_ventana": (50, 300, "int"),
    "hold_barras": (2, 10, "int"),
}


def indicators(df, barras_noche, umbral_caida, vol_ventana, hold_barras):
    close = df["close"]

    ret = close.pct_change()

    # Volatilidad de los retornos (desviación típica) usando solo barras cerradas
    vol = ret.rolling(window=vol_ventana, min_periods=vol_ventana).std()
    vol_shifted = vol.shift(1)

    # Retorno acumulado de las últimas `barras_noche` barras ya cerradas
    ret_acumulado = close.shift(1) / close.shift(1 + barras_noche) - 1.0

    # Caída normalizada en unidades de desviación típica
    caida_normalizada = ret_acumulado / vol_shifted

    out = pd.DataFrame(index=df.index)
    out["ret_1b"] = ret
    out["vol_rolling"] = vol
    out["ret_acumulado_noche"] = ret_acumulado
    out["caida_normalizada"] = caida_normalizada

    return out


def generate_signals(df, barras_noche, umbral_caida, vol_ventana, hold_barras):
    ind = indicators(df, barras_noche, umbral_caida, vol_ventana, hold_barras)

    caida_normalizada = ind["caida_normalizada"]

    entries = caida_normalizada < -umbral_caida
    entries = entries.fillna(False)

    exits = entries.shift(hold_barras)
    exits = exits.fillna(False).astype(bool)

    return entries, exits