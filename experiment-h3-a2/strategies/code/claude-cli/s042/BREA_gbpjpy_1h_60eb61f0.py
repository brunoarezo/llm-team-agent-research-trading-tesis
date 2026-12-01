import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_breakout": (10, 60, "int"),
    "m_exit": (5, 40, "int"),
    "atr_short": (3, 15, "int"),
    "atr_long": (20, 80, "int"),
    "contraction_ratio": (0.4, 0.95, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, n_breakout, m_exit, atr_short, atr_long, contraction_ratio):
    tr = _true_range(df)

    atr_s = tr.rolling(window=atr_short, min_periods=atr_short).mean()
    atr_l = tr.rolling(window=atr_long, min_periods=atr_long).mean()

    atr_ratio = atr_s / atr_l

    # Máximo de las n barras anteriores, excluyendo la barra actual
    highest_prev = df["high"].rolling(window=n_breakout, min_periods=n_breakout).max().shift(1)
    # Mínimo de las m barras anteriores, excluyendo la barra actual
    lowest_prev = df["low"].rolling(window=m_exit, min_periods=m_exit).min().shift(1)

    # El cociente de contracción se evalúa en la barra previa a la ruptura
    atr_ratio_prev = atr_ratio.shift(1)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_short"] = atr_s
    out["atr_long"] = atr_l
    out["atr_ratio"] = atr_ratio
    out["atr_ratio_prev"] = atr_ratio_prev
    out["highest_prev"] = highest_prev
    out["lowest_prev"] = lowest_prev

    return out


def generate_signals(df, n_breakout, m_exit, atr_short, atr_long, contraction_ratio):
    ind = indicators(df, n_breakout, m_exit, atr_short, atr_long, contraction_ratio)

    close = df["close"]

    breakout_cond = close > ind["highest_prev"]
    contraction_cond = ind["atr_ratio_prev"] < contraction_ratio

    entries = breakout_cond & contraction_cond
    entries = entries.fillna(False)

    exit_breakdown = close < ind["lowest_prev"]
    exit_breakdown = exit_breakdown.fillna(False)

    # Salida temporal: hold_bars barras después de cada entrada.
    # hold_bars se deriva de m_exit para no exceder el límite de 5 parámetros,
    # pero se mantiene como concepto separado dentro de la lógica de salida.
    hold_bars = m_exit

    exits = exit_breakdown.copy()

    entry_indices = np.flatnonzero(entries.to_numpy())
    n = len(df)
    time_exit = np.zeros(n, dtype=bool)
    for idx in entry_indices:
        target = idx + hold_bars
        if target < n:
            time_exit[target] = True

    time_exit_series = pd.Series(time_exit, index=df.index)
    exits = (exits | time_exit_series).fillna(False)

    return entries, exits