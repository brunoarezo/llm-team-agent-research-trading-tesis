import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_entrada": (20, 100, "int"),
    "canal_salida": (5, 40, "int"),
    "tendencia_n": (20, 200, "int"),
    "hold_max": (20, 300, "int"),
}


def indicators(df, canal_entrada, canal_salida, tendencia_n, hold_max):
    close = df["close"]

    # Canal de Donchian de entrada: máximo de los `canal_entrada` cierres
    # anteriores, excluyendo la barra en curso (shift(1) antes del rolling).
    donchian_entry_high = close.shift(1).rolling(canal_entrada).max()

    # Canal de Donchian de salida: mínimo de los `canal_salida` cierres
    # anteriores, excluyendo la barra en curso.
    donchian_exit_low = close.shift(1).rolling(canal_salida).min()

    # Media de tendencia de largo plazo (filtro de deriva alcista).
    trend_ma = close.rolling(tendencia_n).mean()

    out = pd.DataFrame(
        {
            "donchian_entry_high": donchian_entry_high,
            "donchian_exit_low": donchian_exit_low,
            "trend_ma": trend_ma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, canal_entrada, canal_salida, tendencia_n, hold_max):
    close = df["close"]
    ind = indicators(df, canal_entrada, canal_salida, tendencia_n, hold_max)

    raw_entry = (close > ind["donchian_entry_high"]) & (close > ind["trend_ma"])
    raw_entry = raw_entry.fillna(False)

    raw_exit_channel = close < ind["donchian_exit_low"]
    raw_exit_channel = raw_exit_channel.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_arr = raw_entry.to_numpy()
    exit_channel_arr = raw_exit_channel.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_channel_arr[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits