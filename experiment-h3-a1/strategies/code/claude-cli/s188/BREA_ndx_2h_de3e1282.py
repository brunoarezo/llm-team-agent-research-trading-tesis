import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras": (5, 60, "int"),
    "mult_tics": (1.0, 4.0, "float"),
    "ult_tics": (5, 60, "int"),
    "n_salida": (3, 40, "int"),
    "hold_max": (5, 100, "int"),
}


def indicators(df, n_barras, mult_tics, ult_tics, n_salida, hold_max):
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Máximo de las n_barras anteriores, excluyendo la barra actual (shift(1) antes del rolling)
    rolling_high = high.shift(1).rolling(window=n_barras, min_periods=n_barras).max()

    # Media de volumen (proxy de actividad de tics) de las ult_tics barras anteriores, excluyendo la actual
    vol_avg = volume.shift(1).rolling(window=ult_tics, min_periods=ult_tics).mean()

    # Ratio de expansión de actividad respecto a la media reciente
    vol_ratio = volume / vol_avg

    # Mínimo de las n_salida barras anteriores (trailing de Donchian corto), excluyendo la actual
    donchian_low = low.shift(1).rolling(window=n_salida, min_periods=n_salida).min()

    out = pd.DataFrame(index=df.index)
    out["rolling_high"] = rolling_high
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["donchian_low"] = donchian_low
    return out


def generate_signals(df, n_barras, mult_tics, ult_tics, n_salida, hold_max):
    ind = indicators(df, n_barras, mult_tics, ult_tics, n_salida, hold_max)
    close = df["close"]

    breakout = close > ind["rolling_high"]
    vol_expansion = ind["vol_ratio"] > mult_tics
    raw_entries = (breakout & vol_expansion).fillna(False)

    donchian_exit = (close < ind["donchian_low"]).fillna(False)

    n = len(df)
    # Arrays nuevos y escribibles (nunca mutar arrays derivados directamente de df/Series)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entries_arr = raw_entries.to_numpy()
    donchian_exit_arr = donchian_exit.to_numpy()

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if donchian_exit_arr[i] or bars_in_trade >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if raw_entries_arr[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s