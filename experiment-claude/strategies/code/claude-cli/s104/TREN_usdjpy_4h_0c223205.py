import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "slope_n": (10, 60, "int"),
    "slope_lag": (3, 20, "int"),
    "exit_n": (5, 40, "int"),
    "max_hold": (10, 120, "int"),
}


def indicators(df, donchian_n, slope_n, slope_lag, exit_n, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Canal Donchian de entrada: máximo de las 'donchian_n' barras cerradas
    # previas a la actual (excluye la barra en curso mediante shift(1)).
    donchian_high = high.rolling(window=donchian_n, min_periods=donchian_n).max().shift(1)

    # Canal Donchian de salida: mínimo de las 'exit_n' barras cerradas previas.
    donchian_low_exit = low.rolling(window=exit_n, min_periods=exit_n).min().shift(1)

    # Media móvil simple del cierre y su valor 'slope_lag' barras atrás,
    # ambas evaluadas con la barra actual ya cerrada (sin adelanto de datos).
    sma_slope = close.rolling(window=slope_n, min_periods=slope_n).mean()
    sma_slope_prev = sma_slope.shift(slope_lag)
    slope = sma_slope - sma_slope_prev

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "donchian_low_exit": donchian_low_exit,
            "sma_slope": sma_slope,
            "sma_slope_prev": sma_slope_prev,
            "slope": slope,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_n, slope_n, slope_lag, exit_n, max_hold):
    ind = indicators(df, donchian_n, slope_n, slope_lag, exit_n, max_hold)
    close = df["close"]

    breakout_up = close > ind["donchian_high"]
    positive_slope = ind["slope"] > 0
    raw_entry = (breakout_up & positive_slope).fillna(False).to_numpy()

    breakdown = (close < ind["donchian_low_exit"]).fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = breakdown[i] or (bars_held >= max_hold)
            if exit_now:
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