import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (7, 21, "int"),
    "n_tend": (30, 120, "int"),
    "ratio_bajo": (0.5, 0.9, "float"),
    "ratio_alto": (0.8, 1.3, "float"),
    "hold_max": (20, 120, "int"),
}


def _atr(df, n_atr):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / n_atr, adjust=False, min_periods=n_atr).mean()
    return atr


def indicators(df, n_atr, n_tend, ratio_bajo, ratio_alto, hold_max):
    atr = _atr(df, n_atr)
    atr_media = atr.rolling(window=200, min_periods=200).mean()
    ratio_vol = atr / atr_media

    sma_tend = df["close"].rolling(window=n_tend, min_periods=n_tend).mean()
    estructura_alcista = df["close"] > sma_tend

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_media_200"] = atr_media
    out["ratio_vol"] = ratio_vol
    out["sma_tend"] = sma_tend
    out["estructura_alcista"] = estructura_alcista.astype(float)
    return out


def generate_signals(df, n_atr, n_tend, ratio_bajo, ratio_alto, hold_max):
    ind = indicators(df, n_atr, n_tend, ratio_bajo, ratio_alto, hold_max)
    ratio_vol = ind["ratio_vol"]
    estructura_alcista = ind["estructura_alcista"] > 0.5

    contraccion = ratio_vol < ratio_bajo
    entries = contraccion & estructura_alcista
    entries = entries.fillna(False)

    expansion = ratio_vol > ratio_alto
    rompe_tendencia = ~estructura_alcista

    n = len(df)
    entries_arr = entries.to_numpy()
    expansion_arr = expansion.fillna(False).to_numpy()
    rompe_arr = rompe_tendencia.fillna(True).to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    en_posicion = False
    barras_en_pos = 0

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            salir = expansion_arr[i] or rompe_arr[i] or barras_en_pos >= hold_max
            if salir:
                exits_arr[i] = True
                en_posicion = False
                barras_en_pos = 0
        else:
            if entries_arr[i]:
                en_posicion = True
                barras_en_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits