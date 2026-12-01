import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (40, 170, "int"),
    "k": (1.2, 3.0, "float"),
    "atr_mult": (1.2, 3.0, "float"),
    "atr_median_window": (50, 200, "int"),
    "max_hold": (10, 80, "int"),
}


def indicators(df, n, k, atr_mult, atr_median_window, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    media = close.rolling(n).mean()
    desv = close.rolling(n).std()
    banda_inferior = media - k * desv

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n).mean()
    atr_mediana = atr.rolling(atr_median_window).median()

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["desv"] = desv
    out["banda_inferior"] = banda_inferior
    out["atr"] = atr
    out["atr_mediana"] = atr_mediana
    out["ratio_atr"] = atr / atr_mediana
    return out


def generate_signals(df, n, k, atr_mult, atr_median_window, max_hold):
    ind = indicators(df, n, k, atr_mult, atr_median_window, max_hold)
    close = df["close"]

    media = ind["media"]
    banda_inferior = ind["banda_inferior"]
    ratio_atr = ind["ratio_atr"]

    close_prev = close.shift(1)
    banda_prev = banda_inferior.shift(1)

    cruce_bajo_banda = (close_prev >= banda_prev) & (close < banda_inferior)
    volatilidad_ok = ratio_atr <= atr_mult

    entries = (cruce_bajo_banda & volatilidad_ok).fillna(False)

    n_rows = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    media_arr = media.to_numpy()
    exits_arr = np.zeros(n_rows, dtype=bool)

    for i in range(n_rows):
        if in_position:
            bars_in_trade += 1
            media_val = media_arr[i]
            salida_por_media = (not math.isnan(media_val)) and (close_arr[i] > media_val)
            salida_por_tiempo = bars_in_trade >= max_hold
            if salida_por_media or salida_por_tiempo:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits