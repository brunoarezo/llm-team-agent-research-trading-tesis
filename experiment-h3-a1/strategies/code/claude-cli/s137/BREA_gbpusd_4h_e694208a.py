import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),
    "comp_n": (5, 30, "int"),
    "comp_ratio": (0.3, 1.0, "float"),
    "vol_mult": (0.8, 2.5, "float"),
    "exit_n": (5, 40, "int"),
}


def indicators(df, don_n, comp_n, comp_ratio, vol_mult, exit_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # Rango verdadero (true range), sin usar información futura.
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_short = tr.rolling(comp_n).mean()
    atr_long = tr.rolling(4 * comp_n).mean()
    compression = atr_short / atr_long

    # Canal de ruptura: máximo de los últimos don_n cierres, excluyendo la barra actual.
    donchian_high = close.shift(1).rolling(don_n).max()

    # Canal opuesto para la salida trailing: mínimo de los últimos exit_n cierres,
    # excluyendo la barra actual.
    donchian_low_exit = close.shift(1).rolling(exit_n).min()

    # Media de tics de las últimas comp_n barras, sin incluir la barra actual.
    vol_avg_prev = volume.shift(1).rolling(comp_n).mean()

    # Compresión medida en la barra anterior a la ruptura.
    compression_prev = compression.shift(1)

    raw_entry = (
        (close > donchian_high)
        & (compression_prev <= comp_ratio)
        & (volume > vol_mult * vol_avg_prev)
    ).fillna(False)

    raw_exit_channel = (close < donchian_low_exit).fillna(False)

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr_short": atr_short,
            "atr_long": atr_long,
            "compression": compression,
            "donchian_high": donchian_high,
            "donchian_low_exit": donchian_low_exit,
            "vol_avg_prev": vol_avg_prev,
            "raw_entry": raw_entry,
            "raw_exit_channel": raw_exit_channel,
        },
        index=df.index,
    )
    return out


def generate_signals(df, don_n, comp_n, comp_ratio, vol_mult, exit_n):
    ind = indicators(df, don_n, comp_n, comp_ratio, vol_mult, exit_n)

    raw_entry = ind["raw_entry"].to_numpy()
    raw_exit_channel = ind["raw_exit_channel"].to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    max_bars = 4 * don_n

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if raw_exit_channel[i] or bars_in_position >= max_bars:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if raw_entry[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits