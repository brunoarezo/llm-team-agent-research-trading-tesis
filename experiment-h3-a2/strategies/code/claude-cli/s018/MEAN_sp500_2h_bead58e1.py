import pandas as pd
import numpy as np


PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "umbral_contraccion": (0.3, 0.9, "float"),
    "n_tend": (10, 100, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, n_atr, umbral_contraccion, n_tend, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # Rango verdadero (true range), causal: solo usa high/low/close actuales y close previo.
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_short = tr.rolling(n_atr, min_periods=n_atr).mean()
    atr_long = tr.rolling(4 * n_atr, min_periods=4 * n_atr).mean()
    contraction_ratio = atr_short / atr_long

    sma_trend = close.rolling(n_tend, min_periods=n_tend).mean()

    # Máximo de los cierres de las n_atr barras ANTERIORES a t (excluye la barra actual).
    prior_high = close.shift(1).rolling(n_atr, min_periods=n_atr).max()

    two_bar_down = (close < close.shift(1)) & (close.shift(1) < close.shift(2))
    contraction = atr_short < (atr_long * umbral_contraccion)
    above_trend = close > sma_trend

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_short"] = atr_short
    out["atr_long"] = atr_long
    out["contraction_ratio"] = contraction_ratio
    out["sma_trend"] = sma_trend
    out["prior_high"] = prior_high
    out["two_bar_down"] = two_bar_down
    out["contraction"] = contraction
    out["above_trend"] = above_trend
    return out


def generate_signals(df, n_atr, umbral_contraccion, n_tend, hold_bars):
    ind = indicators(df, n_atr, umbral_contraccion, n_tend, hold_bars)

    entry_condition = (
        ind["two_bar_down"]
        & ind["contraction"]
        & ind["above_trend"]
        & ind["prior_high"].notna()
    ).values

    close = df["close"].values
    target_arr = ind["prior_high"].values
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    exit_target = np.nan

    for t in range(n):
        if not in_position:
            if entry_condition[t]:
                entries.iloc[t] = True
                in_position = True
                entry_idx = t
                exit_target = target_arr[t]
        else:
            bars_held = t - entry_idx
            if close[t] > exit_target:
                exits.iloc[t] = True
                in_position = False
            elif bars_held >= hold_bars:
                exits.iloc[t] = True
                in_position = False

    return entries, exits