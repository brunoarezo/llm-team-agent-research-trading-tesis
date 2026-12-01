import pandas as pd
import numpy as np

PARAM_SPACE = {
    "comp_n": (5, 30, "int"),
    "comp_mult": (3, 10, "int"),
    "comp_q": (0.35, 0.85, "float"),
    "exit_n": (5, 30, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, comp_n, comp_mult, comp_q, exit_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low

    short_avg_rng = rng.rolling(comp_n).mean()
    long_n = comp_n * comp_mult
    long_avg_rng = rng.rolling(long_n).mean()

    compression_ratio = short_avg_rng / long_avg_rng
    is_compressed = compression_ratio < comp_q

    # techo del rango comprimido: máximo de los highs de las comp_n barras
    # previas a la barra actual (excluye la barra actual)
    range_ceiling = high.shift(1).rolling(comp_n).max()

    # posición del cierre dentro de su propia barra (0=low, 1=high)
    bar_span = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_span

    # canal de salida: mínimo de los lows de las exit_n barras previas
    exit_floor = low.shift(1).rolling(exit_n).min()

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["short_avg_rng"] = short_avg_rng
    out["long_avg_rng"] = long_avg_rng
    out["compression_ratio"] = compression_ratio
    out["is_compressed"] = is_compressed
    out["range_ceiling"] = range_ceiling
    out["close_position"] = close_position
    out["exit_floor"] = exit_floor

    return out


def generate_signals(df, comp_n, comp_mult, comp_q, exit_n, hold_max):
    ind = indicators(df, comp_n, comp_mult, comp_q, exit_n, hold_max)
    close = df["close"]

    # compresión vigente al cierre de la barra anterior (t-1)
    was_compressed = ind["is_compressed"].shift(1).fillna(False).astype(bool)

    breakout_up = close > ind["range_ceiling"]
    upper_third = ind["close_position"] >= (2.0 / 3.0)

    entries = (was_compressed & breakout_up & upper_third).fillna(False)

    # salida por canal (trailing): cierre por debajo del mínimo de exit_n barras previas
    channel_exit = (close < ind["exit_floor"]).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    channel_exit_arr = channel_exit.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if channel_exit_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits