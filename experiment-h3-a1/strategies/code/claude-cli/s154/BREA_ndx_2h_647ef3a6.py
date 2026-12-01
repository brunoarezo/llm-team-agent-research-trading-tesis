import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_canal": (10, 60, "int"),
    "n_tendencia": (20, 150, "int"),
    "mult_vol": (1.0, 3.0, "float"),
    "n_salida": (5, 40, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_canal, n_tendencia, mult_vol, n_salida, hold_max):
    close = df["close"]
    volume = df["volume"]

    n_canal = int(n_canal)
    n_tendencia = int(n_tendencia)
    n_salida = int(n_salida)

    # Máximo de cierre de las últimas n_canal barras, EXCLUYENDO la barra actual
    rolling_max_prev = close.rolling(window=n_canal, min_periods=n_canal).max().shift(1)

    # Media móvil de tendencia de fondo (usa hasta la barra actual, ya cerrada)
    sma_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    # Media de volumen de las últimas n_canal barras, EXCLUYENDO la barra actual
    vol_ma = volume.rolling(window=n_canal, min_periods=n_canal).mean().shift(1)
    vol_ratio = volume / vol_ma

    # Mínimo de cierre de las últimas n_salida barras, EXCLUYENDO la barra actual
    rolling_min_prev = close.rolling(window=n_salida, min_periods=n_salida).min().shift(1)

    out = pd.DataFrame(
        {
            "rolling_max_prev": rolling_max_prev,
            "sma_tendencia": sma_tendencia,
            "vol_ma": vol_ma,
            "vol_ratio": vol_ratio,
            "rolling_min_prev": rolling_min_prev,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_canal, n_tendencia, mult_vol, n_salida, hold_max):
    ind = indicators(df, n_canal, n_tendencia, mult_vol, n_salida, hold_max)
    close = df["close"]
    volume = df["volume"]
    hold_max = int(hold_max)

    entry_cond = (
        (close > ind["rolling_max_prev"])
        & (close > ind["sma_tendencia"])
        & (volume > mult_vol * ind["vol_ma"])
    ).fillna(False).to_numpy(dtype=bool, copy=True)

    exit_channel_cond = (
        close < ind["rolling_min_prev"]
    ).fillna(False).to_numpy(dtype=bool, copy=True)

    n = len(df)
    # Arrays propios, recién creados y escribibles (evita el error de
    # "assignment destination is read-only" que ocurre al mutar vistas
    # numpy derivadas de bloques internos de pandas).
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if exit_channel_cond[i] or bars_in_position >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if entry_cond[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits