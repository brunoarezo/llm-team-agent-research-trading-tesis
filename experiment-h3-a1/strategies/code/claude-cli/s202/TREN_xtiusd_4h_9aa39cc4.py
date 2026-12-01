import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (10, 50, "int"),
    "vol_mult": (0.5, 1.5, "float"),
    "M": (8, 32, "int"),
    "hold_max": (10, 38, "int"),
}


def indicators(df, N, vol_mult, M, hold_max):
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    # Máximo de las últimas N barras EXCLUYENDO la actual (shift(1) antes de
    # la ventana => solo usa información ya cerrada y pasada).
    prev_high = high.shift(1)
    rolling_max_high = prev_high.rolling(window=N, min_periods=N).max()

    # Actividad: media de volumen corta vs. media larga (ventanas fijas
    # ~6 y ~60 barras, ambas con datos ya cerrados).
    vol_fast_avg = volume.rolling(window=6, min_periods=6).mean()
    vol_slow_avg = volume.rolling(window=60, min_periods=60).mean()
    vol_ratio = vol_fast_avg / vol_slow_avg

    # Media móvil de salida.
    sma_exit = close.rolling(window=M, min_periods=M).mean()

    out = pd.DataFrame(index=df.index)
    out["rolling_max_high"] = rolling_max_high
    out["vol_fast_avg"] = vol_fast_avg
    out["vol_slow_avg"] = vol_slow_avg
    out["vol_ratio"] = vol_ratio
    out["sma_exit"] = sma_exit
    return out


def generate_signals(df, N, vol_mult, M, hold_max):
    ind = indicators(df, N, vol_mult, M, hold_max)
    close = df["close"]

    cond_breakout = close > ind["rolling_max_high"]
    cond_vol = ind["vol_ratio"] >= vol_mult
    # .to_numpy(copy=True) garantiza un array propio y escribible, evitando
    # asignar sobre vistas de solo lectura provenientes de pandas.
    raw_entry = (cond_breakout & cond_vol).fillna(False).to_numpy(dtype=bool, copy=True)
    below_sma = (close < ind["sma_exit"]).fillna(False).to_numpy(dtype=bool, copy=True)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if below_sma[i] or bars_in_position >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_in_position = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s