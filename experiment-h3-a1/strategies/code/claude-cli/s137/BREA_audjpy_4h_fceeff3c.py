import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_n": (10, 60, "int"),      # barras para medir el techo de consolidacion (sobre cierres)
    "pos_thr": (0.5, 0.9, "float"),  # posicion minima del cierre dentro del rango de la barra de ruptura
    "trend_n": (10, 100, "int"),     # periodo de la media de tendencia (filtro de alineacion con el carry)
    "exit_n": (5, 40, "int"),        # periodo de la media corta de salida
    "hold_max": (5, 60, "int"),      # numero maximo de barras en posicion
}


def indicators(df, range_n, pos_thr, trend_n, exit_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Techo de consolidacion: maximo de cierres de las range_n barras PREVIAS (desplazado 1),
    # nunca incluye la barra actual -> no usa informacion futura.
    range_high = close.rolling(window=range_n, min_periods=range_n).max().shift(1)

    # Posicion del cierre dentro del rango de la propia barra (0 = minimo, 1 = maximo).
    bar_range = (high - low).replace(0, np.nan)
    bar_position = (close - low) / bar_range

    # Media de tendencia (filtra rupturas alineadas con el carry, causal, incluye la barra actual).
    trend_ma = close.rolling(window=trend_n, min_periods=trend_n).mean()

    # Media corta de salida.
    exit_ma = close.rolling(window=exit_n, min_periods=exit_n).mean()

    out = pd.DataFrame(
        {
            "range_high": range_high,
            "bar_position": bar_position,
            "trend_ma": trend_ma,
            "exit_ma": exit_ma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, range_n, pos_thr, trend_n, exit_n, hold_max):
    ind = indicators(df, range_n, pos_thr, trend_n, exit_n, hold_max)
    close = df["close"]

    breakout = close > ind["range_high"]
    strong_close = ind["bar_position"] > pos_thr
    trend_aligned = close > ind["trend_ma"]

    raw_entries = (breakout & strong_close & trend_aligned).fillna(False).to_numpy()
    exit_trend = (close < ind["exit_ma"]).fillna(False).to_numpy()

    n = len(df)
    final_entries = np.zeros(n, dtype=bool)
    final_exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_trend[i] or bars_held >= hold_max:
                final_exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entries[i]:
                final_entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(final_entries, index=df.index)
    exits = pd.Series(final_exits, index=df.index)
    return entries, exits