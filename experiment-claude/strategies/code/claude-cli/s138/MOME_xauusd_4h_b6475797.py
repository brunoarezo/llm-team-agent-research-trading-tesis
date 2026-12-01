import pandas as pd
import numpy as np

PARAM_SPACE = {
    "break_n": (10, 120, "int"),    # longitud del canal de ruptura de máximos
    "slow": (20, 200, "int"),       # periodo de la SMA larga (filtro de tendencia)
    "slope_n": (5, 60, "int"),      # barras atrás para medir la pendiente de la SMA larga
    "exit_n": (5, 80, "int"),       # longitud del canal opuesto de salida
    "hold_max": (10, 150, "int"),   # máximo de barras en posición (stop temporal)
}


def indicators(df, break_n, slow, slope_n, exit_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Máximo de los 'break_n' cierres previos (excluye la barra actual).
    highest_close_break = close.shift(1).rolling(window=break_n, min_periods=break_n).max()

    # Mínimo de los 'exit_n' cierres previos (excluye la barra actual) -> canal opuesto de salida.
    lowest_close_exit = close.shift(1).rolling(window=exit_n, min_periods=exit_n).min()

    # Media móvil larga y su valor 'slope_n' barras atrás, para medir la pendiente.
    sma_slow = close.rolling(window=slow, min_periods=slow).mean()
    sma_slow_shift = sma_slow.shift(slope_n)
    sma_slow_slope = sma_slow - sma_slow_shift

    # Posición del cierre dentro del rango de la barra (0 = mínimo, 1 = máximo).
    rng = (high - low).replace(0, np.nan)
    close_position = (close - low) / rng
    close_position = close_position.fillna(0.0)

    out = pd.DataFrame(
        {
            "highest_close_break": highest_close_break,
            "lowest_close_exit": lowest_close_exit,
            "sma_slow": sma_slow,
            "sma_slow_shift": sma_slow_shift,
            "sma_slow_slope": sma_slow_slope,
            "close_position": close_position,
        },
        index=df.index,
    )
    return out


def generate_signals(df, break_n, slow, slope_n, exit_n, hold_max):
    ind = indicators(df, break_n, slow, slope_n, exit_n, hold_max)
    close = df["close"]

    breakout = close > ind["highest_close_break"]
    slope_positive = ind["sma_slow"] > ind["sma_slow_shift"]
    upper_third = ind["close_position"] >= 0.66

    raw_entry = (breakout & slope_positive & upper_third).fillna(False).to_numpy()

    raw_exit_channel = (close < ind["lowest_close_exit"]).fillna(False).to_numpy()
    raw_exit_trend = (close < ind["sma_slow"]).fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if raw_exit_channel[i] or raw_exit_trend[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits