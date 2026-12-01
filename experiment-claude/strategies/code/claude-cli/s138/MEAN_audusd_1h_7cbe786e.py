import pandas as pd
import numpy as np

PARAM_SPACE = {
    "banda_n": (10, 40, "int"),
    "banda_k": (1.0, 3.0, "float"),
    "tic_ratio": (0.5, 1.3, "float"),
    "min_anchura": (0.0005, 0.02, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, banda_n, banda_k, tic_ratio, min_anchura, hold_max):
    close = df["close"]
    volume = df["volume"]

    sma = close.rolling(banda_n).mean()
    std = close.rolling(banda_n).std()

    banda_superior = sma + banda_k * std
    banda_inferior = sma - banda_k * std

    # anchura relativa de la banda, medida sobre el cierre de la barra actual
    anchura = (banda_superior - banda_inferior) / close

    # actividad de tics: volumen actual vs media de las 20 barras previas (incluye la actual)
    vol_media = volume.rolling(20).mean()
    volumen_ratio = volume / vol_media

    out = pd.DataFrame(
        {
            "sma": sma,
            "std": std,
            "banda_superior": banda_superior,
            "banda_inferior": banda_inferior,
            "anchura": anchura,
            "vol_media": vol_media,
            "volumen_ratio": volumen_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, banda_n, banda_k, tic_ratio, min_anchura, hold_max):
    ind = indicators(df, banda_n, banda_k, tic_ratio, min_anchura, hold_max)

    close = df["close"]
    sma = ind["sma"]
    banda_inferior = ind["banda_inferior"]
    anchura = ind["anchura"]
    volumen_ratio = ind["volumen_ratio"]

    # condiciones de entrada, evaluadas sobre la barra ya cerrada
    cond_extremo = close < banda_inferior
    cond_volumen = volumen_ratio < tic_ratio
    cond_anchura = anchura > min_anchura

    entry_signal = (cond_extremo & cond_volumen & cond_anchura).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    sma_vals = sma.values
    entry_vals = entry_signal.values

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            sma_i = sma_vals[i]
            recovered = (not np.isnan(sma_i)) and close_vals[i] >= sma_i
            timed_out = bars_in_position >= hold_max
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0

    return entries, exits