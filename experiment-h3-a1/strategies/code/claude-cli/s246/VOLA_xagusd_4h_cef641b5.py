import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_donch": (10, 60, "int"),
    "k_vol": (1.0, 3.0, "float"),
    "n_vol": (5, 40, "int"),
    "n_exit": (3, 20, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_donch, k_vol, n_vol, n_exit, hold_max):
    n_donch = int(n_donch)
    n_vol = int(n_vol)
    n_exit = int(n_exit)
    hold_max = int(hold_max)

    high = df["high"]
    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    # Máximo de Donchian sobre las n_donch barras PREVIAS (excluye la barra actual)
    donchian_high = high.shift(1).rolling(window=n_donch, min_periods=n_donch).max()

    # Media de volumen de las últimas n_vol barras CERRADAS (excluye la barra actual)
    volume_ma = volume.shift(1).rolling(window=n_vol, min_periods=n_vol).mean()
    volume_threshold = k_vol * volume_ma

    # Mínimo de las últimas n_exit barras CERRADAS (excluye la barra actual), para la salida
    exit_low = low.shift(1).rolling(window=n_exit, min_periods=n_exit).min()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["volume_ma"] = volume_ma
    out["volume_threshold"] = volume_threshold
    out["exit_low"] = exit_low
    out["close"] = close
    out["volume"] = volume
    return out


def generate_signals(df, n_donch, k_vol, n_vol, n_exit, hold_max):
    n_donch = int(n_donch)
    n_vol = int(n_vol)
    n_exit = int(n_exit)
    hold_max = int(hold_max)

    ind = indicators(df, n_donch, k_vol, n_vol, n_exit, hold_max)

    close = df["close"].values
    volume = df["volume"].values
    donchian_high = ind["donchian_high"].values
    volume_threshold = ind["volume_threshold"].values
    exit_low = ind["exit_low"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            below_exit_low = (
                not np.isnan(exit_low[i]) and close[i] < exit_low[i]
            )
            time_stop = bars_since_entry >= hold_max
            if below_exit_low or time_stop:
                exits[i] = True
                in_position = False
                bars_since_entry = 0
        else:
            breakout = (
                not np.isnan(donchian_high[i]) and close[i] > donchian_high[i]
            )
            vol_expansion = (
                not np.isnan(volume_threshold[i]) and volume[i] > volume_threshold[i]
            )
            if breakout and vol_expansion:
                entries[i] = True
                in_position = True
                bars_since_entry = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits