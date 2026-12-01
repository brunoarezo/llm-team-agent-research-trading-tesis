import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "compression_pct": (10.0, 50.0, "float"),
    "exit_n": (3, 25, "int"),
    "max_hold": (10, 120, "int"),
}


def indicators(df, donchian_n, compression_pct, exit_n, max_hold):
    # Valores continuos intermedios, calculados solo con datos hasta la barra
    # actual (rolling termina en t, nunca mira hacia adelante).
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high = high.rolling(donchian_n).max()
    donchian_low = low.rolling(donchian_n).min()
    channel_width = (donchian_high - donchian_low) / close

    # Percentil móvil del ancho del canal sobre las últimas 250 barras.
    width_threshold = channel_width.rolling(250, min_periods=50).quantile(
        compression_pct / 100.0
    )

    exit_low = low.rolling(exit_n).min()

    out = pd.DataFrame(index=df.index)
    out["channel_width"] = channel_width
    out["width_threshold"] = width_threshold
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["exit_low"] = exit_low
    return out


def generate_signals(df, donchian_n, compression_pct, exit_n, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high = high.rolling(donchian_n).max()
    donchian_low = low.rolling(donchian_n).min()
    channel_width = (donchian_high - donchian_low) / close
    width_threshold = channel_width.rolling(250, min_periods=50).quantile(
        compression_pct / 100.0
    )

    # Compresión: ancho de la barra previa por debajo de su percentil,
    # medido con datos ya cerrados (todo shiftado a la barra t-1).
    channel_width_prev = channel_width.shift(1)
    width_threshold_prev = width_threshold.shift(1)
    compression = channel_width_prev < width_threshold_prev

    # Ruptura: el cierre de la barra previa (t-1) supera el máximo de
    # donchian_n barras anteriores a ella, es decir, el rolling-max de high
    # que termina en t-2 (shift(2) antes del rolling evita usar t-1 o t).
    breakout_ref = high.shift(2).rolling(donchian_n).max()
    prev_close = close.shift(1)
    breakout = prev_close > breakout_ref

    raw_entries = compression & breakout

    # Salida por trailing de Donchian corto: mínimo de exit_n barras
    # anteriores a la actual (shift(1) antes del rolling, sin mirar la
    # barra en curso).
    exit_low_prev = low.shift(1).rolling(exit_n).min()
    trailing_exit = close < exit_low_prev

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    raw_entries_vals = raw_entries.to_numpy()
    trailing_exit_vals = trailing_exit.to_numpy()

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if trailing_exit_vals[i] or bars_in_position >= max_hold:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if raw_entries_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0

    return entries, exits