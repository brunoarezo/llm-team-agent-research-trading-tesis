import numpy as np
import pandas as pd

PARAM_SPACE = {
    "donchian_n": (5, 40, "int"),
    "ma_larga": (20, 180, "int"),
    "salida_n": (3, 20, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, donchian_n, ma_larga, salida_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Máximo de las `donchian_n` barras previas, excluyendo la barra actual.
    donchian_high = high.rolling(window=donchian_n, min_periods=donchian_n).max().shift(1)

    # Media móvil simple de fondo (filtro de tendencia estructural).
    ma_larga_serie = close.rolling(window=ma_larga, min_periods=ma_larga).mean()

    # Mínimo de las `salida_n` barras previas, excluyendo la barra actual (canal de salida, más corto).
    salida_low = low.rolling(window=salida_n, min_periods=salida_n).min().shift(1)

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "ma_larga": ma_larga_serie,
            "salida_low": salida_low,
        },
        index=df.index,
    )
    # hold_max no genera un indicador continuo propio (es un contador de barras),
    # pero condiciona la salida temporal en generate_signals.
    out["hold_max"] = float(hold_max)
    return out


def generate_signals(df, donchian_n, ma_larga, salida_n, hold_max):
    ind = indicators(df, donchian_n, ma_larga, salida_n, hold_max)
    close = df["close"]

    raw_entry = (close > ind["donchian_high"]) & (close > ind["ma_larga"])
    raw_entry = raw_entry.fillna(False).to_numpy()

    raw_exit_channel = (close < ind["salida_low"]).fillna(False).to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if raw_exit_channel[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                continue  # no reabrir en la misma barra en que se cierra

        if (not in_position) and raw_entry[i]:
            entries_arr[i] = True
            in_position = True
            bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits