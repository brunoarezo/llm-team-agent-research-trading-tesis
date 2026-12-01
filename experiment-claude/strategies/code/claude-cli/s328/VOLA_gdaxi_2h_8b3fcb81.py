import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "lookback": (30, 150, "int"),
    "pct_compresion": (0.05, 0.45, "float"),
    "donchian_n": (5, 40, "int"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, atr_n, lookback, pct_compresion, donchian_n, hold_max):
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

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # percentil rolling del ATR entre sus propios valores pasados (sin mirar al futuro)
    atr_percentile = atr.rolling(lookback, min_periods=lookback).apply(
        lambda x: (x < x[-1]).sum() / (len(x) - 1) if len(x) > 1 else np.nan,
        raw=True,
    )

    donchian_high = high.rolling(donchian_n, min_periods=donchian_n).max()
    donchian_low = low.rolling(donchian_n, min_periods=donchian_n).min()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_percentile"] = atr_percentile
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    return out


def generate_signals(df, atr_n, lookback, pct_compresion, donchian_n, hold_max):
    ind = indicators(df, atr_n, lookback, pct_compresion, donchian_n, hold_max)
    close = df["close"]

    # Todo lo usado para decidir en la barra t se refiere a valores ya
    # cerrados en t-1 (compresión) y al canal formado ANTES de la barra t.
    atr_prev = ind["atr"].shift(1)
    atr_pct_prev = ind["atr_percentile"].shift(1)
    donchian_high_prev = ind["donchian_high"].shift(1)
    donchian_low_prev = ind["donchian_low"].shift(1)

    compresion = atr_pct_prev < pct_compresion
    ruptura_alcista = close > donchian_high_prev

    entries = (compresion & ruptura_alcista).fillna(False)

    ruptura_bajista = (close < donchian_low_prev).fillna(False)

    # salida por tiempo: hold_max barras desde cada entrada
    entry_idx = pd.Series(np.where(entries.values, np.arange(len(df)), np.nan), index=df.index)
    entry_idx = entry_idx.ffill()
    bar_idx = pd.Series(np.arange(len(df)), index=df.index)
    bars_since_entry = bar_idx - entry_idx
    salida_tiempo = (bars_since_entry >= hold_max).fillna(False)

    exits = (ruptura_bajista | salida_tiempo).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits