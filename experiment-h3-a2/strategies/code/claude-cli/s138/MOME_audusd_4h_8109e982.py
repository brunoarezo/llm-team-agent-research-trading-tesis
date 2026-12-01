import pandas as pd
import numpy as np

PARAM_SPACE = {
    "break_n": (10, 60, "int"),      # lookback de barras para el máximo de ruptura
    "close_pos": (0.50, 0.90, "float"),  # umbral del tercio superior del rango de la barra
    "atr_n": (7, 30, "int"),         # periodo del ATR (expansión de volatilidad)
    "exit_n": (5, 30, "int"),        # lookback del canal opuesto de salida
    "hold_max": (10, 60, "int"),     # máximo de barras en la posición
}


def indicators(df, break_n, close_pos, atr_n, exit_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Máximo de los high de las break_n barras cerradas ANTERIORES (excluye la actual)
    prior_high_break = high.rolling(break_n).max().shift(1)

    # Mínimo de los low de las exit_n barras cerradas ANTERIORES (canal opuesto, excluye la actual)
    prior_low_exit = low.rolling(exit_n).min().shift(1)

    # Posición del cierre dentro del rango de la barra actual
    rng = (high - low).replace(0, np.nan)
    close_pos_ratio = (close - low) / rng

    # ATR (True Range con SMA) y su media de referencia para detectar expansión
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()
    atr_avg = atr.rolling(atr_n * 3).mean()

    out = pd.DataFrame(
        {
            "prior_high_break": prior_high_break,
            "prior_low_exit": prior_low_exit,
            "close_pos_ratio": close_pos_ratio,
            "atr": atr,
            "atr_avg": atr_avg,
        },
        index=df.index,
    )
    return out


def generate_signals(df, break_n, close_pos, atr_n, exit_n, hold_max):
    ind = indicators(df, break_n, close_pos, atr_n, exit_n, hold_max)
    close = df["close"]

    entry_cond = (
        (close > ind["prior_high_break"])
        & (ind["close_pos_ratio"] > close_pos)
        & (ind["atr"] > ind["atr_avg"])
    ).fillna(False)

    exit_channel_cond = (close < ind["prior_low_exit"]).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_vals = entry_cond.to_numpy()
    exit_vals = exit_channel_cond.to_numpy()
    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_vals[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits