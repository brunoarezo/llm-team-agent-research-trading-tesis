import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_donchian": (20, 100, "int"),
    "factor_actividad": (0.5, 3.0, "float"),
    "n_tendencia": (50, 300, "int"),
    "n_salida": (5, 40, "int"),
    "hold_max": (20, 200, "int"),
}


def indicators(df, n_donchian, factor_actividad, n_tendencia, n_salida, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Máximo de los máximos de las n_donchian barras ANTERIORES a la barra actual
    donchian_high = high.rolling(n_donchian).max().shift(1)

    # Media móvil de actividad (volumen/tics) de 100 barras, de la propia barra
    activity_ma = volume.rolling(100).mean()
    activity_ratio = volume / activity_ma

    # Tendencia mayor
    trend_sma = close.rolling(n_tendencia).mean()

    # Mínimo de los mínimos de las últimas n_salida barras ANTERIORES a la barra actual
    exit_low = low.rolling(n_salida).min().shift(1)

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "activity_ratio": activity_ratio,
            "activity_ma": activity_ma,
            "trend_sma": trend_sma,
            "exit_low": exit_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_donchian, factor_actividad, n_tendencia, n_salida, hold_max):
    close = df["close"]

    ind = indicators(df, n_donchian, factor_actividad, n_tendencia, n_salida, hold_max)

    # Señales "crudas" evaluadas sobre la última barra CERRADA (índice t usa solo
    # datos disponibles hasta t, ya que donchian_high y exit_low están shift(1)).
    breakout_raw = close > ind["donchian_high"]
    activity_ok_raw = ind["activity_ratio"] > factor_actividad
    trend_ok_raw = close > ind["trend_sma"]
    entry_signal_raw = breakout_raw & activity_ok_raw & trend_ok_raw

    exit_trailing_raw = close < ind["exit_low"]

    # Todas las series se desplazan una barra: la decisión se toma con la barra
    # t ya cerrada, y se ejecuta en la apertura de la barra t+1.
    entry_signal = entry_signal_raw.shift(1).fillna(False).astype(bool)
    exit_trailing = exit_trailing_raw.shift(1).fillna(False).astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_arr = entry_signal.to_numpy()
    exit_trailing_arr = exit_trailing.to_numpy()

    position = False
    bars_held = 0

    for i in range(n):
        if position:
            bars_held += 1
            if exit_trailing_arr[i] or bars_held >= hold_max:
                exits[i] = True
                position = False
                bars_held = 0
                continue  # no reentrar en la misma barra en que se cierra

        if not position and entry_arr[i]:
            entries[i] = True
            position = True
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits