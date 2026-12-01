import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_down": (2, 6, "int"),      # nº de cierres consecutivos a la baja para disparar la señal
    "k_atr": (0.3, 3.0, "float"), # distancia mínima (en ATR) por debajo de la media móvil
    "n_atr": (5, 30, "int"),      # periodo del ATR
    "n_ma": (10, 60, "int"),      # periodo de la media móvil de referencia
    "hold_bars": (3, 20, "int"),  # nº máximo de barras en la posición
}


def indicators(df, n_down, k_atr, n_atr, n_ma, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Racha de cierres consecutivos a la baja (solo con información pasada)
    diff = close.diff()
    down = diff < 0
    grp = (~down).cumsum()
    down_streak = down.groupby(grp).cumcount() + 1
    down_streak = down_streak.where(down, 0).astype(float)

    # ATR clásico (True Range suavizado con media móvil simple)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    # Media móvil de referencia y umbral inferior
    ma = close.rolling(n_ma, min_periods=n_ma).mean()
    lower_threshold = ma - k_atr * atr

    # Máximo (high) de las últimas n_down barras: define el "rango" del tramo bajista
    range_high = high.rolling(n_down, min_periods=n_down).max()

    out = pd.DataFrame(
        {
            "down_streak": down_streak,
            "atr": atr,
            "ma": ma,
            "lower_threshold": lower_threshold,
            "range_high": range_high,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_down, k_atr, n_atr, n_ma, hold_bars):
    ind = indicators(df, n_down, k_atr, n_atr, n_ma, hold_bars)

    close = df["close"]
    entries_raw = (ind["down_streak"] >= n_down) & (close < ind["lower_threshold"])

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entries_raw_vals = entries_raw.values
    close_vals = close.values
    range_high_vals = ind["range_high"].values

    in_position = False
    entry_idx = -1
    exit_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if close_vals[i] > exit_level or bars_held >= hold_bars:
                exits[i] = True
                in_position = False
        else:
            if entries_raw_vals[i] and not np.isnan(range_high_vals[i]):
                entries[i] = True
                in_position = True
                entry_idx = i
                exit_level = range_high_vals[i]

    return (
        pd.Series(entries, index=df.index),
        pd.Series(exits, index=df.index),
    )