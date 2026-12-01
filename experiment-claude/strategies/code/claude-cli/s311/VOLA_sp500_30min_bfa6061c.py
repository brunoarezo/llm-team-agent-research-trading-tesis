import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "lookback": (3, 20, "int"),
    "exp_mult": (1.2, 3.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, atr_n, lookback, exp_mult, hold_bars):
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    norm_range = tr / atr

    peak_expansion = (norm_range > exp_mult).rolling(lookback, min_periods=1).max().fillna(0).astype(bool)
    # shift(1) so "últimas lookback barras" no incluye la barra actual, y el pico
    # se evalúa antes de comprobar la contracción de la barra ya cerrada.
    peak_in_window = peak_expansion.shift(1).fillna(False).astype(bool)

    contraction_now = norm_range < 1.0

    rolling_min_low = df["low"].rolling(lookback, min_periods=1).min().shift(1)
    not_new_low = df["close"] > rolling_min_low

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["norm_range"] = norm_range
    out["peak_in_window"] = peak_in_window.astype(float)
    out["contraction_now"] = contraction_now.astype(float)
    out["not_new_low"] = not_new_low.astype(float)
    return out


def generate_signals(df, atr_n, lookback, exp_mult, hold_bars):
    ind = indicators(df, atr_n, lookback, exp_mult, hold_bars)

    norm_range = ind["norm_range"]
    peak_in_window = ind["peak_in_window"].astype(bool)
    contraction_now = ind["contraction_now"].astype(bool)
    not_new_low = ind["not_new_low"].astype(bool)

    valid = norm_range.notna()

    entries = (peak_in_window & contraction_now & not_new_low & valid).fillna(False)

    reexpansion = (norm_range > exp_mult).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        exit_i = min(i + hold_bars, n - 1)
        found_reexp = False
        for j in range(i + 1, exit_i + 1):
            if reexpansion.iloc[j]:
                exits.iloc[j] = True
                found_reexp = True
                break
        if not found_reexp:
            exits.iloc[exit_i] = True

    return entries, exits