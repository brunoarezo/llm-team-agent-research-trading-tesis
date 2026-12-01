import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (10, 60, "int"),
    "k_exp": (1.3, 3.0, "float"),
    "n_ma": (10, 60, "int"),
    "hold_max": (4, 48, "int"),
}


def indicators(df, n_atr, k_exp, n_ma, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    true_range = high - low

    # Media del rango de las n_atr barras ANTERIORES, excluyendo la barra actual.
    range_mean_prev = true_range.rolling(window=n_atr, min_periods=n_atr).mean().shift(1)

    range_expansion_ratio = true_range / range_mean_prev

    close_position_in_range = (close - low) / (high - low)

    ma_close = close.rolling(window=n_ma, min_periods=n_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["range_mean_prev"] = range_mean_prev
    out["range_expansion_ratio"] = range_expansion_ratio
    out["close_position_in_range"] = close_position_in_range
    out["ma_close"] = ma_close
    out["close_below_ma"] = close < ma_close

    return out


def generate_signals(df, n_atr, k_exp, n_ma, hold_max):
    ind = indicators(df, n_atr, k_exp, n_ma, hold_max)

    capitulation_bar = (
        (ind["range_expansion_ratio"] > k_exp)
        & (ind["close_position_in_range"] < 0.33)
        & ind["close_below_ma"]
    )

    # Entrada en la apertura de la barra siguiente a la barra de capitulación.
    entries = capitulation_bar.shift(1).fillna(False).astype(bool)

    close = df["close"]
    ma_close = ind["ma_close"]
    normalization = close > ma_close

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entry_idx_pos = None

    idx = df.index
    for i in range(n):
        if in_position:
            bars_held += 1
            if bool(normalization.iloc[i]) or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

        if not in_position and bool(entries.iloc[i]):
            in_position = True
            bars_held = 0

    return entries, exits