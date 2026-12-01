import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "sma_trend": (10, 100, "int"),
    "exit_n": (3, 25, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, donchian_n, sma_trend, exit_n, hold_max):
    close = df["close"]

    # Canal de ruptura: máximo de los 'donchian_n' cierres PREVIOS (excluye la barra actual)
    donchian_high = close.shift(1).rolling(donchian_n, min_periods=donchian_n).max()

    # Filtro de tendencia: SMA de la barra anterior (evita usar el cierre actual dentro de su propio filtro)
    sma_line = close.rolling(sma_trend, min_periods=sma_trend).mean().shift(1)

    # Canal de salida: mínimo de los 'exit_n' cierres PREVIOS
    exit_low = close.shift(1).rolling(exit_n, min_periods=exit_n).min()

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "sma_trend": sma_line,
            "exit_low": exit_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_n, sma_trend, exit_n, hold_max):
    close = df["close"]
    ind = indicators(df, donchian_n, sma_trend, exit_n, hold_max)

    donchian_high = ind["donchian_high"]
    sma_line = ind["sma_trend"]
    exit_low = ind["exit_low"]

    # Señales crudas (causales, sin mirar al futuro)
    raw_entry = (close > donchian_high) & (close > sma_line)
    raw_channel_exit = close < exit_low

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    raw_entry_vals = raw_entry.to_numpy()
    raw_exit_vals = raw_channel_exit.to_numpy()

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if raw_exit_vals[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits