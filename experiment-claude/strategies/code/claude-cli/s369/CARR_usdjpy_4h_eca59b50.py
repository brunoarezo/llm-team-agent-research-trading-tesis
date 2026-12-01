import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (50, 250, "int"),
    "pullback_len": (5, 40, "int"),
    "pullback_atr": (0.3, 2.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, ma_len, pullback_len, pullback_atr, hold_max):
    close = df["close"]
    high = df["high"]

    sma = close.rolling(ma_len, min_periods=ma_len).mean()

    tr = _true_range(df)
    atr = tr.rolling(14, min_periods=14).mean()

    roll_max_prev = high.rolling(pullback_len, min_periods=pullback_len).max().shift(1)
    pullback = roll_max_prev - close

    atr_limit = pullback_atr * atr

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["roll_max_prev"] = roll_max_prev
    out["pullback"] = pullback
    out["atr_limit"] = atr_limit
    return out


def generate_signals(df, ma_len, pullback_len, pullback_atr, hold_max):
    close = df["close"]

    ind = indicators(df, ma_len, pullback_len, pullback_atr, hold_max)
    sma = ind["sma"]
    roll_max_prev = ind["roll_max_prev"]
    pullback = ind["pullback"]
    atr_limit = ind["atr_limit"]

    above_sma = close > sma
    pullback_in_range = (pullback > 0) & (pullback < atr_limit)

    raw_entry = (above_sma & pullback_in_range).fillna(False)
    # desplazamos una barra adicional para asegurar que todas las series
    # usadas en la decisión correspondan a información ya cerrada
    entries = raw_entry.shift(1).fillna(False).astype(bool).copy()

    # resolución del retroceso: el precio supera el máximo previo de la ventana
    breakout_exit = (close > roll_max_prev).fillna(False)
    breakout_exit = breakout_exit.shift(1).fillna(False).astype(bool)

    # ruptura de la estructura de financiación
    structure_broken = (close < sma).fillna(False)
    structure_broken = structure_broken.shift(1).fillna(False).astype(bool)

    # barras transcurridas desde la última entrada (causal, sin mirar al futuro)
    n = len(entries)
    idx = np.arange(n, dtype=float)
    entry_positions = np.where(entries.to_numpy(copy=True), idx, np.nan)
    last_entry_idx = pd.Series(entry_positions, index=entries.index).ffill()
    bars_since_entry = pd.Series(idx, index=entries.index) - last_entry_idx
    hold_exit = (bars_since_entry >= hold_max) & last_entry_idx.notna()
    hold_exit = hold_exit.fillna(False).astype(bool)

    exits = (breakout_exit | structure_broken | hold_exit).copy()

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits