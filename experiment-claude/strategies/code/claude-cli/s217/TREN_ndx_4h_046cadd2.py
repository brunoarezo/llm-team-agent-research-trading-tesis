import numpy as np
import pandas as pd

PARAM_SPACE = {
    "don_in": (5, 40, "int"),     # lookback para el breakout de entrada (canal superior)
    "mom_n": (5, 60, "int"),      # lookback del momentum de confirmacion
    "don_out": (5, 40, "int"),    # lookback del canal de salida (trailing)
    "hold_max": (20, 300, "int"), # maximo de barras en posicion (tenencia multisemanal)
}


def indicators(df, don_in, mom_n, don_out, hold_max):
    close = df["close"]

    # Canal de entrada: maximo de las don_in barras previas, excluyendo la actual.
    donchian_upper = close.shift(1).rolling(window=don_in, min_periods=don_in).max()

    # Canal de salida: minimo de las don_out barras previas, excluyendo la actual.
    donchian_lower = close.shift(1).rolling(window=don_out, min_periods=don_out).min()

    # Momentum de series temporales: retorno acumulado de las mom_n barras previas.
    momentum = close - close.shift(mom_n)

    out = pd.DataFrame(index=df.index)
    out["donchian_upper"] = donchian_upper
    out["donchian_lower"] = donchian_lower
    out["momentum"] = momentum
    out["hold_max"] = float(hold_max)
    return out


def generate_signals(df, don_in, mom_n, don_out, hold_max):
    ind = indicators(df, don_in, mom_n, don_out, hold_max)

    close = df["close"].to_numpy()
    upper = ind["donchian_upper"].to_numpy()
    lower = ind["donchian_lower"].to_numpy()
    momentum = ind["momentum"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            channel_exit = (not np.isnan(lower[i])) and (close[i] < lower[i])
            time_exit = bars_in_pos >= hold_max
            if channel_exit or time_exit:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
                continue

        if not in_position:
            valid = (not np.isnan(upper[i])) and (not np.isnan(momentum[i]))
            if valid and close[i] > upper[i] and momentum[i] > 0:
                entries[i] = True
                in_position = True
                bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits