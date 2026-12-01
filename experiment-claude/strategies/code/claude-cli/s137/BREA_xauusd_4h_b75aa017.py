import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (10, 60, "int"),
    "n_tendencia": (30, 200, "int"),
    "pendiente_lag": (5, 40, "int"),
    "n_salida": (5, 40, "int"),
    "hold_max": (10, 120, "int"),
}


def indicators(df, n_canal, n_tendencia, pendiente_lag, n_salida, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de Donchian para la ruptura de entrada: máximo de los HIGH de las
    # n_canal barras anteriores, excluyendo la barra actual (shift(1)).
    upper_channel = high.rolling(n_canal).max().shift(1)

    # Canal de Donchian opuesto para la salida: mínimo de los LOW de las
    # n_salida barras anteriores, excluyendo la barra actual.
    lower_channel = low.rolling(n_salida).min().shift(1)

    # Filtro de tendencia de largo plazo: media móvil simple sobre close,
    # calculada con barras ya cerradas.
    sma_tendencia = close.rolling(n_tendencia).mean()

    # Valor de la media hace pendiente_lag barras, para medir su pendiente.
    sma_tendencia_lag = sma_tendencia.shift(pendiente_lag)
    slope = sma_tendencia - sma_tendencia_lag

    out = pd.DataFrame(
        {
            "upper_channel": upper_channel,
            "lower_channel": lower_channel,
            "sma_tendencia": sma_tendencia,
            "sma_tendencia_lag": sma_tendencia_lag,
            "slope": slope,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_canal, n_tendencia, pendiente_lag, n_salida, hold_max):
    ind = indicators(df, n_canal, n_tendencia, pendiente_lag, n_salida, hold_max)
    close = df["close"]

    entry_cond = (
        (close > ind["upper_channel"])
        & (close > ind["sma_tendencia"])
        & (ind["slope"] > 0)
    )
    exit_channel_cond = close < ind["lower_channel"]

    entry_arr = entry_cond.fillna(False).to_numpy()
    exit_arr = exit_channel_cond.fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1

    # Se simula el estado de la posición barra a barra únicamente para poder
    # aplicar la salida por tiempo máximo (hold_max), que depende de cuántas
    # barras han pasado desde la entrada. No se usa información futura: en
    # cada paso i solo se leen entry_arr[i] y exit_arr[i], ya calculados con
    # datos hasta la barra i.
    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                entries[i] = True
                in_position = True
                entry_bar = i
        else:
            bars_held = i - entry_bar
            if exit_arr[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits