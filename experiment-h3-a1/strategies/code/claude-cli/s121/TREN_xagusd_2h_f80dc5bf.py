import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_n": (20, 100, "int"),
    "exit_n": (10, 60, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "vol_n": (10, 60, "int"),
    "max_hold": (20, 300, "int"),
}


def indicators(df, entry_n, exit_n, vol_mult, vol_n, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Canal de entrada: máximo de las entry_n barras ANTERIORES (excluye la actual)
    donchian_high_entry = high.shift(1).rolling(window=entry_n, min_periods=entry_n).max()

    # Canal de salida corto: mínimo de las exit_n barras ANTERIORES (excluye la actual)
    donchian_low_exit = low.shift(1).rolling(window=exit_n, min_periods=exit_n).min()

    # Media del volumen de tics de las últimas vol_n barras ANTERIORES (excluye la actual)
    vol_avg = volume.shift(1).rolling(window=vol_n, min_periods=vol_n).mean()

    # Ratio de volumen respecto a su media (valor continuo para diagnóstico)
    vol_ratio = volume / vol_avg
    vol_threshold = vol_mult * vol_avg

    out = pd.DataFrame(
        {
            "donchian_high_entry": donchian_high_entry,
            "donchian_low_exit": donchian_low_exit,
            "vol_avg": vol_avg,
            "vol_ratio": vol_ratio,
            "vol_threshold": vol_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_n, exit_n, vol_mult, vol_n, max_hold):
    ind = indicators(df, entry_n, exit_n, vol_mult, vol_n, max_hold)
    close = df["close"]
    volume = df["volume"]

    # Condiciones crudas (sin estado) de ruptura y salida por canal opuesto
    entry_raw = (close > ind["donchian_high_entry"]) & (volume > ind["vol_threshold"])
    exit_raw = close < ind["donchian_low_exit"]

    entry_raw = entry_raw.fillna(False).to_numpy()
    exit_raw = exit_raw.fillna(False).to_numpy()

    n = len(df)
    entries_list = [False] * n
    exits_list = [False] * n

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_raw[i]:
                entries_list[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_raw[i] or bars_held >= max_hold:
                exits_list[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_list, index=df.index, dtype=bool)
    exits = pd.Series(exits_list, index=df.index, dtype=bool)

    return entries, exits