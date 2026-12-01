import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (10, 20, "int"),
    "n_tendencia": (10, 60, "int"),
    "n_atr": (5, 30, "int"),
    "mult_vol": (1.0, 4.0, "float"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, hora_entrada, n_tendencia, n_atr, mult_vol, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_media = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    tr_prev = tr.shift(1)
    atr_media_prev = atr_media.shift(1)

    hora = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["true_range"] = tr
    out["atr_media"] = atr_media
    out["tr_prev"] = tr_prev
    out["atr_media_prev"] = atr_media_prev
    out["hora"] = hora
    out["es_hora_entrada"] = (hora == hora_entrada).astype(int)
    return out


def generate_signals(df, hora_entrada, n_tendencia, n_atr, mult_vol, hold_bars):
    ind = indicators(df, hora_entrada, n_tendencia, n_atr, mult_vol, hold_bars)

    close = df["close"]

    estructura_ok = close > ind["sma_tendencia"]
    sin_choque = ind["tr_prev"] <= (mult_vol * ind["atr_media_prev"])
    en_hora = ind["hora"] == hora_entrada

    condiciones_validas = (
        ind["sma_tendencia"].notna()
        & ind["atr_media_prev"].notna()
        & ind["tr_prev"].notna()
    )

    entries = en_hora & estructura_ok & sin_choque & condiciones_validas
    entries = entries.fillna(False)

    n = len(df)
    idx_entradas = np.flatnonzero(entries.to_numpy())

    exits = np.zeros(n, dtype=bool)
    for i in idx_entradas:
        salida_idx = i + hold_bars
        if salida_idx < n:
            exits[salida_idx] = True

    exits = pd.Series(exits, index=df.index)

    return entries, exits