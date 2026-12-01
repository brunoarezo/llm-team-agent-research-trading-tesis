import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (100, 300, "int"),
    "pullback_n": (5, 30, "int"),
    "pullback_atr": (0.5, 3.0, "float"),
    "hold_bars": (10, 120, "int"),
}


def indicators(df, ma_largo, pullback_n, pullback_atr, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Media móvil larga que define la estructura alcista de carry
    sma_largo = close.rolling(window=ma_largo, min_periods=ma_largo).mean()

    # ATR(14) clásico, sin lookahead (prev_close vía shift(1))
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr14 = true_range.rolling(window=14, min_periods=14).mean()

    # Máximo reciente y distancia de retroceso desde ese máximo
    rolling_high = high.rolling(window=pullback_n, min_periods=pullback_n).max()
    pullback_dist = rolling_high - close
    pullback_threshold = pullback_atr * atr14

    out = pd.DataFrame(
        {
            "sma_largo": sma_largo,
            "atr14": atr14,
            "rolling_high": rolling_high,
            "pullback_dist": pullback_dist,
            "pullback_threshold": pullback_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_largo, pullback_n, pullback_atr, hold_bars):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, ma_largo, pullback_n, pullback_atr, hold_bars)

    # Estructura de carry intacta: precio por encima de la media larga
    structure_up = close > ind["sma_largo"]

    # Retroceso somero: la caída desde el máximo reciente es menor que
    # pullback_atr veces el ATR(14)
    shallow_pullback = ind["pullback_dist"] < ind["pullback_threshold"]

    # Reanudación confirmada: la barra cierra por encima de su apertura
    bullish_bar = close > open_

    entries = (structure_up & shallow_pullback & bullish_bar).fillna(False).astype(bool)

    # Salida por rotura de estructura
    structure_broken = (close < ind["sma_largo"]).fillna(False)

    # Salida por tiempo máximo en posición (hold_bars barras desde la
    # última entrada), calculada sin usar información futura: para cada
    # barra se mira cuántas barras pasaron desde la última señal de
    # entrada ya observada (forward-fill de índices pasados).
    n = len(df)
    idx = np.arange(n)
    entry_positions = np.where(entries.values, idx, np.nan)
    last_entry_idx = pd.Series(entry_positions, index=df.index).ffill()
    bars_since_entry = idx - last_entry_idx.values
    hold_exceeded = pd.Series(bars_since_entry >= hold_bars, index=df.index)
    hold_exceeded = hold_exceeded & last_entry_idx.notna()

    exits = (structure_broken | hold_exceeded).fillna(False).astype(bool)

    return entries, exits