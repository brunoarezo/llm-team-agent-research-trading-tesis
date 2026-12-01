import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rapida": (5, 30, "int"),
    "n_lenta": (30, 100, "int"),
    "n_atr": (5, 30, "int"),
    "atr_mult": (1.0, 4.0, "float"),
    "lookback_pullback": (2, 10, "int"),
}


def indicators(df, n_rapida, n_lenta, n_atr, atr_mult, lookback_pullback):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_rapida = close.rolling(n_rapida).mean()
    sma_lenta = close.rolling(n_lenta).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(n_atr).mean()

    stop_line = sma_rapida - atr_mult * atr

    tocado_reciente = (
        (low <= sma_rapida)
        .rolling(lookback_pullback)
        .max()
        .astype(bool)
    )

    out = pd.DataFrame(index=df.index)
    out["sma_rapida"] = sma_rapida
    out["sma_lenta"] = sma_lenta
    out["atr"] = atr
    out["stop_line"] = stop_line
    out["tocado_reciente"] = tocado_reciente
    return out


def generate_signals(df, n_rapida, n_lenta, n_atr, atr_mult, lookback_pullback):
    close = df["close"]
    ind = indicators(df, n_rapida, n_lenta, n_atr, atr_mult, lookback_pullback)

    sma_rapida = ind["sma_rapida"]
    sma_lenta = ind["sma_lenta"]
    stop_line = ind["stop_line"]
    tocado_reciente = ind["tocado_reciente"]

    tendencia_alcista = (close > sma_lenta) & (sma_rapida > sma_lenta)
    vuelve_sobre_rapida = close > sma_rapida
    pullback_previo = tocado_reciente.shift(1).fillna(False).astype(bool)

    entries = tendencia_alcista & vuelve_sobre_rapida & pullback_previo
    entries = entries.fillna(False)

    exits = (close < stop_line) | (close < sma_lenta)
    exits = exits.fillna(False)

    return entries, exits