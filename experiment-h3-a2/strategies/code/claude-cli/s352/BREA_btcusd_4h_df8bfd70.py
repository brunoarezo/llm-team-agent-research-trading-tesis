import pandas as pd
import numpy as np

PARAM_SPACE = {
    "chan_window": (10, 50, "int"),
    "squeeze_pct": (10.0, 50.0, "float"),
    "close_pos_min": (0.5, 0.9, "float"),
    "exit_window": (5, 30, "int"),
    "max_hold": (10, 80, "int"),
}


def indicators(df, chan_window, squeeze_pct, close_pos_min, exit_window, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    chan_window = int(chan_window)
    exit_window = int(exit_window)

    # Máximo y mínimo del canal, calculados sobre barras ya cerradas
    # (excluyendo la actual), usando el máximo de closes como pide la entrada.
    prior_close_max = close.shift(1).rolling(chan_window).max()
    prior_close_min = close.shift(1).rolling(chan_window).min()

    # Anchura del canal usando high/low de las últimas chan_window barras
    # cerradas antes de la actual (sin mirar la barra en curso).
    roll_high = high.shift(1).rolling(chan_window).max()
    roll_low = low.shift(1).rolling(chan_window).min()
    chan_width = (roll_high - roll_low) / close.shift(1)

    # Percentil histórico de la anchura del canal, sobre una ventana de
    # 500 periodos pasados (sin incluir el valor actual).
    squeeze_threshold = chan_width.shift(1).rolling(500, min_periods=50).quantile(
        squeeze_pct / 100.0
    )

    # Posición del cierre dentro del rango de su propia barra (0=mínimo, 1=máximo)
    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    # Canal corto de salida (mínimo de closes previos, sin mirar la barra actual)
    exit_channel_min = close.shift(1).rolling(exit_window).min()

    out = pd.DataFrame(index=df.index)
    out["prior_close_max"] = prior_close_max
    out["chan_width"] = chan_width
    out["squeeze_threshold"] = squeeze_threshold
    out["close_position"] = close_position
    out["exit_channel_min"] = exit_channel_min

    return out


def generate_signals(df, chan_window, squeeze_pct, close_pos_min, exit_window, max_hold):
    ind = indicators(df, chan_window, squeeze_pct, close_pos_min, exit_window, max_hold)
    close = df["close"]

    breakout = close > ind["prior_close_max"]
    was_squeezed = ind["chan_width"] < ind["squeeze_threshold"]
    strong_close = ind["close_position"] >= close_pos_min

    entries = (breakout & was_squeezed & strong_close).fillna(False)

    exit_break = (close < ind["exit_channel_min"]).fillna(False)

    # Salida por tiempo: max_hold barras desde cada entrada, respetando que
    # solo se puede estar en una posición a la vez (se usa el conteo de
    # barras desde la última entrada activa).
    n = len(df)
    entries_arr = entries.to_numpy()
    exit_break_arr = exit_break.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    max_hold = int(max_hold)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_break_arr[i] or bars_in_trade >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits