import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "exit_n": (5, 20, "int"),
    "hold_max": (20, 100, "int"),
}


def indicators(df, donchian_n, exit_n, hold_max):
    close = df["close"]

    # Canal Donchian de entrada: máximo de los donchian_n cierres previos,
    # excluyendo la barra actual (shift(1) evita usar el cierre en curso).
    donchian_upper = close.rolling(window=donchian_n, min_periods=donchian_n).max().shift(1)

    # Canal Donchian de salida: mínimo de los exit_n cierres previos,
    # también excluyendo la barra actual.
    donchian_lower = close.rolling(window=exit_n, min_periods=exit_n).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["donchian_upper"] = donchian_upper
    out["donchian_lower"] = donchian_lower
    out["close"] = close
    return out


def generate_signals(df, donchian_n, exit_n, hold_max):
    ind = indicators(df, donchian_n, exit_n, hold_max)
    close = df["close"]

    upper = ind["donchian_upper"]
    lower = ind["donchian_lower"]

    # Condiciones crudas de ruptura, sin mirar al futuro: comparan el cierre
    # ya confirmado de la barra actual contra canales construidos con barras
    # estrictamente anteriores.
    breakout_up = (close > upper).fillna(False)
    breakout_down = (close < lower).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    breakout_up_vals = breakout_up.to_numpy()
    breakout_down_vals = breakout_down.to_numpy()
    entries_vals = np.zeros(n, dtype=bool)
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if breakout_up_vals[i]:
                entries_vals[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if breakout_down_vals[i] or bars_held >= hold_max:
                exits_vals[i] = True
                in_position = False

    entries[:] = entries_vals
    exits[:] = exits_vals

    return entries, exits