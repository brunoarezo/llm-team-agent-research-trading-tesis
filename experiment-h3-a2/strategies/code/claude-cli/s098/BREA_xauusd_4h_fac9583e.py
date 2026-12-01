import pandas as pd
import numpy as np

PARAM_SPACE = {
    "D": (60, 200, "int"),        # lookback para el máximo de cierres (breakout), ~120
    "C": (15, 60, "int"),         # ventana del rango medio verdadero (ATR), ~30
    "M": (3, 10, "int"),          # multiplicador de C para la ventana de mediana de contracción, ~6
    "E": (20, 80, "int"),         # lookback del trailing Donchian de salida, ~40
    "hold_max": (20, 120, "int"), # barras máximas en posición, ~60
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, D, C, M, E, hold_max):
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(C).mean()
    atr_median = atr.rolling(C * M).median()

    # Máximo/mínimo de cierres PREVIOS (excluyendo la barra actual) para evitar look-ahead
    highest_prior_close = close.shift(1).rolling(D).max()
    lowest_prior_close = close.shift(1).rolling(E).min()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["highest_prior_close"] = highest_prior_close
    out["lowest_prior_close"] = lowest_prior_close
    out["contraction_ratio"] = atr / atr_median
    return out


def generate_signals(df, D, C, M, E, hold_max):
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(C).mean()
    atr_median = atr.rolling(C * M).median()

    highest_prior_close = close.shift(1).rolling(D).max()
    lowest_prior_close = close.shift(1).rolling(E).min()

    breakout = (close > highest_prior_close).fillna(False).to_numpy()
    contraction = (atr < atr_median).fillna(False).to_numpy()
    exit_cond = (close < lowest_prior_close).fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_cond[i] or bars_in_trade >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if breakout[i] and contraction[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits