import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),        # ventana para el rango verdadero medio (ATR)
    "rank_n": (60, 300, "int"),     # ventana para el percentil del ATR (contexto histórico)
    "pct_low": (0.05, 0.35, "float"),  # umbral de contracción sostenida (percentil bajo)
    "trend_n": (20, 100, "int"),    # ventana de la media móvil de régimen
    "hold_bars": (5, 40, "int"),    # barras máximas en posición
}


def _rolling_percentile_rank(window):
    """Percentil (0-1) del último valor de la ventana respecto al resto de la ventana."""
    last = window[-1]
    if len(window) <= 1:
        return np.nan
    return np.sum(window < last) / (len(window) - 1)


def indicators(df, atr_n, rank_n, pct_low, trend_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)

    # Rango verdadero (true range), usando solo el cierre anterior (ya cerrado)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR: media móvil causal del rango verdadero
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # Percentil del ATR actual dentro de su ventana histórica (causal, incluye la barra actual)
    atr_percentile = atr.rolling(window=rank_n, min_periods=rank_n).apply(
        _rolling_percentile_rank, raw=True
    )

    # Régimen de tendencia: media móvil de cierres
    trend_sma = close.rolling(window=trend_n, min_periods=trend_n).mean()
    trend_distance = close / trend_sma - 1.0
    uptrend = close > trend_sma

    contraction = atr_percentile < pct_low

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr": atr,
            "atr_percentile": atr_percentile,
            "trend_sma": trend_sma,
            "trend_distance": trend_distance,
            "uptrend": uptrend.astype(float),
            "contraction": contraction.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, rank_n, pct_low, trend_n, hold_bars):
    ind = indicators(df, atr_n, rank_n, pct_low, trend_n, hold_bars)

    uptrend = ind["uptrend"].fillna(0).astype(bool)
    contraction = ind["contraction"].fillna(0).astype(bool)
    atr_percentile = ind["atr_percentile"]

    entries = (contraction & uptrend).fillna(False)

    # Bloque contiguo desde la última entrada, calculado de forma causal (sin mirar al futuro)
    entry_cum = entries.cumsum()
    bars_since_entry = entries.groupby(entry_cum).cumcount()
    has_entry_yet = entry_cum > 0

    time_exit = has_entry_yet & (bars_since_entry >= hold_bars)
    vol_resolved_exit = (atr_percentile > 0.6).fillna(False)
    trend_broken_exit = ~uptrend

    exits = (time_exit | vol_resolved_exit | trend_broken_exit).fillna(False)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits