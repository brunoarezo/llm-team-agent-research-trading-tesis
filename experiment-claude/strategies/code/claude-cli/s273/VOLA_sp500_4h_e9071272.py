import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "n_lookback": (30, 150, "int"),
    "pct_bajo": (0.05, 0.35, "float"),
    "n_filtro": (20, 150, "int"),
    "hold_max": (5, 60, "int"),
}


def _atr(df, n_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    return atr


def indicators(df, n_atr, n_lookback, pct_bajo, n_filtro, hold_max):
    atr = _atr(df, n_atr)

    # Percentil bajo del ATR sobre las n_lookback barras pasadas (incluida la actual, ya cerrada)
    atr_pct_rank = atr.rolling(window=n_lookback, min_periods=n_lookback).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )

    atr_mediana = atr.rolling(window=n_lookback, min_periods=n_lookback).median()

    sma_filtro = df["close"].rolling(window=n_filtro, min_periods=n_filtro).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pct_rank"] = atr_pct_rank
    out["atr_mediana"] = atr_mediana
    out["sma_filtro"] = sma_filtro
    out["umbral_pct_bajo"] = pct_bajo
    return out


def generate_signals(df, n_atr, n_lookback, pct_bajo, n_filtro, hold_max):
    ind = indicators(df, n_atr, n_lookback, pct_bajo, n_filtro, hold_max)

    atr = ind["atr"]
    atr_pct_rank = ind["atr_pct_rank"]
    atr_mediana = ind["atr_mediana"]
    sma_filtro = ind["sma_filtro"]

    contraccion_extrema = atr_pct_rank <= pct_bajo
    regimen_no_bajista = df["close"] > sma_filtro

    entries_raw = (contraccion_extrema & regimen_no_bajista).fillna(False)

    expansion_materializada = (atr > atr_mediana).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries_raw.to_numpy()
    expansion_arr = expansion_materializada.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if entries_arr[i]:
                entries_out[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir_por_expansion = expansion_arr[i]
            salir_por_tiempo = barras_en_posicion >= hold_max
            if salir_por_expansion or salir_por_tiempo:
                exits_out[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits