import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (8, 40, "int"),
    "vol_n": (10, 50, "int"),
    "vol_mult": (0.8, 2.2, "float"),
    "exit_n": (4, 25, "int"),
    "atr_mult": (1.5, 5.5, "float"),
}

_ATR_PERIOD = 14  # ventana fija para el ATR del stop; no es parámetro libre


def indicators(df, donchian_n, vol_n, vol_mult, exit_n, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Canal de ruptura: máximo de las últimas donchian_n barras YA CERRADAS,
    # sin incluir la barra actual (shift(1) tras el rolling).
    donchian_high = high.rolling(donchian_n, min_periods=donchian_n).max().shift(1)

    # Mediana histórica de volumen de tics, también excluyendo la barra actual,
    # y el umbral resultante al aplicar el multiplicador.
    vol_median = volume.rolling(vol_n, min_periods=vol_n).median().shift(1)
    vol_threshold = vol_median * vol_mult

    # Canal opuesto (más corto) usado como salida por reversión de tendencia.
    exit_low = low.rolling(exit_n, min_periods=exit_n).min().shift(1)

    # ATR (rango verdadero promedio) causal, usado para el stop de cola.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(_ATR_PERIOD, min_periods=_ATR_PERIOD).mean()

    return pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "vol_median": vol_median,
            "vol_threshold": vol_threshold,
            "exit_low": exit_low,
            "true_range": tr,
            "atr": atr,
        },
        index=df.index,
    )


def generate_signals(df, donchian_n, vol_n, vol_mult, exit_n, atr_mult):
    ind = indicators(df, donchian_n, vol_n, vol_mult, exit_n, atr_mult)

    close = df["close"]
    high = df["high"]
    volume = df["volume"]
    donchian_high = ind["donchian_high"]
    vol_threshold = ind["vol_threshold"]
    exit_low = ind["exit_low"]
    atr = ind["atr"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    running_max_high = np.nan

    close_vals = close.to_numpy()
    high_vals = high.to_numpy()
    volume_vals = volume.to_numpy()
    donchian_vals = donchian_high.to_numpy()
    vol_thr_vals = vol_threshold.to_numpy()
    exit_low_vals = exit_low.to_numpy()
    atr_vals = atr.to_numpy()

    for i in range(n):
        c = close_vals[i]
        h = high_vals[i]

        if in_position:
            # Actualiza el máximo alcanzado desde la entrada (usa solo hasta la barra actual).
            if h > running_max_high:
                running_max_high = h

            stop_level = running_max_high - atr_mult * atr_vals[i]
            channel_exit = c < exit_low_vals[i]
            stop_exit = c < stop_level

            if channel_exit or stop_exit:
                exits.iloc[i] = True
                in_position = False
                running_max_high = np.nan
        else:
            breakout = c > donchian_vals[i]
            high_participation = volume_vals[i] > vol_thr_vals[i]

            if breakout and high_participation:
                entries.iloc[i] = True
                in_position = True
                running_max_high = h

    return entries, exits