import numpy as np
import pandas as pd

PARAM_SPACE = {
    "us_close_hour": (17, 23, "int"),       # hora (según índice) que marca el cierre de la sesión americana
    "eu_open_hour": (5, 11, "int"),         # hora (según índice) que marca la apertura de la sesión europea
    "n_bars": (3, 12, "int"),               # nº de barras de la sesión americana usadas para medir momentum y rango
    "close_pos_threshold": (0.15, 0.5, "float"),  # umbral de posición del cierre dentro del rango (tercio inferior)
    "hold_bars": (6, 18, "int"),            # nº máximo de barras en posición si no llega la apertura europea
}


def indicators(df, us_close_hour, eu_open_hour, n_bars, close_pos_threshold, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Momentum de las últimas n_bars barras (usa solo información pasada, ventana rolling trailing)
    momentum = close - close.shift(n_bars)

    # Rango (máximo/mínimo) de las últimas n_bars barras, incluyendo la barra actual
    roll_high = high.rolling(window=n_bars, min_periods=n_bars).max()
    roll_low = low.rolling(window=n_bars, min_periods=n_bars).min()
    rng = roll_high - roll_low

    # Posición relativa del cierre dentro de ese rango: 0 = en el mínimo, 1 = en el máximo
    close_pos = (close - roll_low) / rng.replace(0, np.nan)

    hour_of_day = pd.Series(df.index.hour, index=df.index)

    return pd.DataFrame(
        {
            "momentum": momentum,
            "roll_high": roll_high,
            "roll_low": roll_low,
            "close_pos": close_pos,
            "hour_of_day": hour_of_day,
        },
        index=df.index,
    )


def generate_signals(df, us_close_hour, eu_open_hour, n_bars, close_pos_threshold, hold_bars):
    ind = indicators(df, us_close_hour, eu_open_hour, n_bars, close_pos_threshold, hold_bars)

    hours = df.index.hour
    is_us_close_bar = hours == us_close_hour

    # Condición de entrada: en la barra de cierre americano, momentum negativo
    # y cierre en el tercio inferior del rango de las últimas n_bars barras.
    weak_momentum = ind["momentum"] < 0
    weak_close_position = ind["close_pos"] <= close_pos_threshold

    entries = is_us_close_bar & weak_momentum & weak_close_position
    entries = entries.fillna(False)

    # Salida: en la primera barra de apertura europea tras la entrada,
    # o a las hold_bars barras si esa hora no llega antes.
    n = len(df)
    hour_arr = hours.values
    entry_positions = np.where(entries.values)[0]

    exits = pd.Series(False, index=df.index)

    for pos in entry_positions:
        max_pos = min(pos + hold_bars, n - 1)
        exit_pos = None
        for j in range(pos + 1, max_pos + 1):
            if hour_arr[j] == eu_open_hour:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = max_pos
        exits.iloc[exit_pos] = True

    return entries, exits