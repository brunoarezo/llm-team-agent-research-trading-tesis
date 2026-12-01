import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lookback": (10, 40, "int"),
    "m_ma_exit": (5, 25, "int"),
    "h_max_bars": (3, 20, "int"),
    "close_pos_thresh": (0.5, 0.85, "float"),
}


def indicators(df, n_lookback, m_ma_exit, h_max_bars, close_pos_thresh):
    low = df["low"]
    high = df["high"]
    close = df["close"]

    # Mínimo de las N barras previas, sin incluir la barra actual
    prev_min_low = low.shift(1).rolling(window=n_lookback, min_periods=n_lookback).min()

    # Posición del cierre dentro del rango de la barra actual
    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    # Media móvil simple para la salida
    sma_exit = close.rolling(window=m_ma_exit, min_periods=m_ma_exit).mean()

    # Barrido: mínimo actual rompe por debajo del mínimo previo de N barras
    sweep_break = low < prev_min_low

    # Recuperación: cierre vuelve por encima del mínimo previo roto
    close_recovers = close > prev_min_low

    out = pd.DataFrame(index=df.index)
    out["prev_min_low"] = prev_min_low
    out["close_position"] = close_position
    out["sma_exit"] = sma_exit
    out["sweep_break"] = sweep_break.astype(float)
    out["close_recovers"] = close_recovers.astype(float)
    return out


def generate_signals(df, n_lookback, m_ma_exit, h_max_bars, close_pos_thresh):
    close = df["close"]
    ind = indicators(df, n_lookback, m_ma_exit, h_max_bars, close_pos_thresh)

    prev_min_low = ind["prev_min_low"]
    close_position = ind["close_position"]
    sma_exit = ind["sma_exit"]

    valid = prev_min_low.notna() & close_position.notna() & sma_exit.notna()

    sweep_break = df["low"] < prev_min_low
    close_recovers = close > prev_min_low
    close_in_upper_third = close_position > close_pos_thresh

    entry_signal_bar = valid & sweep_break & close_recovers & close_in_upper_third

    # La entrada real se ejecuta en la apertura de la barra siguiente:
    # desplazamos la señal detectada en el cierre de la barra actual una posición hacia adelante.
    entries = entry_signal_bar.shift(1, fill_value=False)

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    sma_arr = sma_exit.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            sma_val = sma_arr[i]
            exit_by_ma = (not np.isnan(sma_val)) and (close_arr[i] > sma_val)
            exit_by_time = bars_in_position >= h_max_bars
            if exit_by_ma or exit_by_time:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
        # La entrada se procesa después de evaluar la salida de la barra actual,
        # de modo que una nueva entrada en esta misma barra abre la posición siguiente.
        if entries_arr[i] and not in_position:
            in_position = True
            bars_in_position = 0

    exits = pd.Series(exits_arr, index=df.index)
    entries = pd.Series(entries_arr, index=df.index)

    return entries, exits