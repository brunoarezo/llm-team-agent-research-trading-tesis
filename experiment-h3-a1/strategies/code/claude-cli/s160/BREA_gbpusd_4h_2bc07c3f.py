import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "exit_n": (3, 30, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, donchian_n, vol_mult, exit_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    donchian_n = int(donchian_n)
    exit_n = int(exit_n)
    hold_max = int(hold_max)

    # Canal de entrada: máximo de las N barras anteriores, excluyendo la actual.
    entry_channel_high = high.rolling(donchian_n).max().shift(1)

    # Canal de salida: mínimo de las exit_n barras anteriores, excluyendo la actual.
    exit_channel_low = low.rolling(exit_n).min().shift(1)

    # Media de volumen de tics de las últimas 50 barras, excluyendo la actual.
    avg_volume_50 = volume.rolling(50).mean().shift(1)

    # Ratio de participación de la barra actual respecto a su media histórica.
    volume_ratio = volume / avg_volume_50

    # Distancia relativa del cierre respecto al máximo del canal de entrada.
    breakout_strength = (close - entry_channel_high) / entry_channel_high

    out = pd.DataFrame(index=df.index)
    out["entry_channel_high"] = entry_channel_high
    out["exit_channel_low"] = exit_channel_low
    out["avg_volume_50"] = avg_volume_50
    out["volume_ratio"] = volume_ratio
    out["breakout_strength"] = breakout_strength
    return out


def generate_signals(df, donchian_n, vol_mult, exit_n, hold_max):
    ind = indicators(df, donchian_n, vol_mult, exit_n, hold_max)
    close = df["close"]
    low = df["low"]

    hold_max = int(hold_max)

    breakout_cond = close > ind["entry_channel_high"]
    volume_cond = ind["volume_ratio"] >= vol_mult
    raw_entries = (breakout_cond & volume_cond).fillna(False)

    exit_channel_cond = (close < ind["exit_channel_low"]).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    raw_entries_arr = raw_entries.to_numpy()
    exit_cond_arr = exit_channel_cond.to_numpy()

    for i in range(n):
        if not in_position:
            if raw_entries_arr[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            time_stop = bars_in_trade >= hold_max
            if exit_cond_arr[i] or time_stop:
                exits[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits