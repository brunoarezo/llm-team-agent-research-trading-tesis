import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_n": (20, 80, "int"),
    "exit_n": (5, 40, "int"),
    "hold_max": (20, 200, "int"),
}


def indicators(df, entry_n, exit_n, hold_max):
    close = df["close"]

    # Canal de Donchian superior (entrada): máximo de los últimos entry_n
    # cierres previos, excluyendo la barra en curso.
    upper_channel = close.shift(1).rolling(window=entry_n, min_periods=entry_n).max()

    # Canal de Donchian inferior (salida): mínimo de los últimos exit_n
    # cierres previos, excluyendo la barra en curso.
    lower_channel = close.shift(1).rolling(window=exit_n, min_periods=exit_n).min()

    out = pd.DataFrame(index=df.index)
    out["upper_channel"] = upper_channel
    out["lower_channel"] = lower_channel
    out["close"] = close
    return out


def generate_signals(df, entry_n, exit_n, hold_max):
    ind = indicators(df, entry_n, exit_n, hold_max)
    close = ind["close"]
    upper_channel = ind["upper_channel"]
    lower_channel = ind["lower_channel"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    breakout = close > upper_channel
    breakdown = close < lower_channel

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    upper_vals = upper_channel.values
    lower_vals = lower_channel.values
    breakout_vals = breakout.values
    breakdown_vals = breakdown.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            # Señal de salida: ruptura a la baja del canal corto, o límite
            # de barras en posición sin haberse perforado el canal.
            if breakdown_vals[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if breakout_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits