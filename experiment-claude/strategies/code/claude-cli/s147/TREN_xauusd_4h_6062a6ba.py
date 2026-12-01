import numpy as np
import pandas as pd

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "sma_n": (20, 100, "int"),
    "slope_lag": (3, 20, "int"),
    "exit_n": (5, 40, "int"),
    "hold_max": (10, 120, "int"),
}


def indicators(df, donchian_n, sma_n, slope_lag, exit_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_n = int(donchian_n)
    sma_n = int(sma_n)
    slope_lag = int(slope_lag)
    exit_n = int(exit_n)

    # Canal de Donchian de entrada: máximo de las N barras previas, excluyendo la actual.
    donchian_upper = high.rolling(donchian_n, min_periods=donchian_n).max().shift(1)

    # Canal de Donchian de salida (trailing): mínimo de las M barras previas, excluyendo la actual.
    donchian_lower_exit = low.rolling(exit_n, min_periods=exit_n).min().shift(1)

    # Media móvil larga y su valor rezagado para medir pendiente por signo.
    sma = close.rolling(sma_n, min_periods=sma_n).mean()
    sma_lag = sma.shift(slope_lag)
    slope = sma - sma_lag

    out = pd.DataFrame(
        {
            "donchian_upper": donchian_upper,
            "donchian_lower_exit": donchian_lower_exit,
            "sma": sma,
            "sma_lag": sma_lag,
            "slope": slope,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_n, sma_n, slope_lag, exit_n, hold_max):
    donchian_n = int(donchian_n)
    sma_n = int(sma_n)
    slope_lag = int(slope_lag)
    exit_n = int(exit_n)
    hold_max = int(hold_max)

    ind = indicators(df, donchian_n, sma_n, slope_lag, exit_n, hold_max)

    close = df["close"].to_numpy(dtype="float64", copy=True)
    upper = ind["donchian_upper"].to_numpy(dtype="float64", copy=True)
    lower_exit = ind["donchian_lower_exit"].to_numpy(dtype="float64", copy=True)
    slope = ind["slope"].to_numpy(dtype="float64", copy=True)

    n = len(df)
    # Arrays de salida creados desde cero: siempre son escribibles.
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    entry_cond = (close > upper) & (slope > 0.0)
    # Las filas sin ventana completa (NaN) no pueden dar señal.
    entry_cond = entry_cond & ~np.isnan(upper) & ~np.isnan(slope)

    valid_exit_level = ~np.isnan(lower_exit)

    in_position = False
    bars_held = 0

    for t in range(n):
        if not in_position:
            if entry_cond[t]:
                entries_arr[t] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            exit_by_channel = valid_exit_level[t] and (close[t] < lower_exit[t])
            exit_by_time = bars_held >= hold_max
            if exit_by_channel or exit_by_time:
                exits_arr[t] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits