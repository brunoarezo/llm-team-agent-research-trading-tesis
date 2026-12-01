import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 60, "int"),
    "k_entrada": (1.0, 3.0, "float"),
    "frac_mecha": (0.1, 0.6, "float"),
    "max_vol": (0.005, 0.05, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, ventana, k_entrada, frac_mecha, max_vol, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    m = close.rolling(ventana).mean().shift(1)
    sd = close.rolling(ventana).std().shift(1)

    rango = (high - low).replace(0, np.nan)
    frac_close_low = (close - low) / rango

    vol_rel = sd / m

    banda_inferior = m - k_entrada * sd

    out = pd.DataFrame(index=df.index)
    out["media"] = m
    out["desviacion"] = sd
    out["banda_inferior"] = banda_inferior
    out["frac_close_low"] = frac_close_low
    out["vol_relativa"] = vol_rel

    return out


def generate_signals(df, ventana, k_entrada, frac_mecha, max_vol, hold_max):
    close = df["close"]

    ind = indicators(df, ventana, k_entrada, frac_mecha, max_vol, hold_max)
    m = ind["media"]
    banda_inferior = ind["banda_inferior"]
    frac_close_low = ind["frac_close_low"]
    vol_rel = ind["vol_relativa"]

    cond_extremo = close < banda_inferior
    cond_rechazo = frac_close_low > frac_mecha
    cond_vol = vol_rel < max_vol

    entries = (cond_extremo & cond_rechazo & cond_vol).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            precio_actual = close.iloc[i]
            media_actual = m.iloc[i]
            vuelve_a_media = (not np.isnan(media_actual)) and (precio_actual > media_actual)
            tiempo_agotado = barras_en_posicion >= hold_max

            if vuelve_a_media or tiempo_agotado:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entries.iloc[i]:
                en_posicion = True
                barras_en_posicion = 0

    return entries, exits