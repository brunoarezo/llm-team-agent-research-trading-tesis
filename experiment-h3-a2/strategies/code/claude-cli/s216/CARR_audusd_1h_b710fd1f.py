import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (30, 150, "int"),
    "look_n": (10, 60, "int"),
    "pull_min": (0.2, 1.5, "float"),
    "pull_max": (1.5, 4.0, "float"),
}


def indicators(df, trend_n, look_n, pull_min, pull_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    sma_trend = close.rolling(trend_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()

    # Máximo de las últimas look_n barras, usando solo información hasta la barra anterior
    # (la barra actual se compara contra el máximo previo, no contra sí misma)
    rolling_high = high.rolling(look_n).max().shift(1)

    pullback_atr = (rolling_high - close) / atr14

    out = pd.DataFrame({
        "sma_trend": sma_trend,
        "atr14": atr14,
        "rolling_high": rolling_high,
        "pullback_atr": pullback_atr,
        "close_above_trend": (close > sma_trend).astype(float),
        "bullish_bar": (close > open_).astype(float),
    }, index=df.index)

    return out


def generate_signals(df, trend_n, look_n, pull_min, pull_max):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, trend_n, look_n, pull_min, pull_max)

    structure_up = close > ind["sma_trend"]
    shallow_pullback = (ind["pullback_atr"] >= pull_min) & (ind["pullback_atr"] <= pull_max)
    stabilizing = close > open_

    valid = ind["sma_trend"].notna() & ind["atr14"].notna() & ind["rolling_high"].notna()

    entries = structure_up & shallow_pullback & stabilizing & valid
    entries = entries.fillna(False)

    # Salida: el cierre supera el máximo de referencia vigente en la entrada,
    # o la estructura se rompe (cierre bajo la media móvil larga)
    target_hit = close > ind["rolling_high"]
    structure_broken = close < ind["sma_trend"]

    exits = (target_hit | structure_broken) & valid
    exits = exits.fillna(False)

    return entries, exits