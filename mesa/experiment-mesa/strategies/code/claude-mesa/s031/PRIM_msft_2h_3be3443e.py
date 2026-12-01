import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (5, 20, "int"),
    "h": (1, 5, "int"),
    "g": (20, 200, "int"),
}


def indicators(df, n, h, g):
    """
    Valores continuos intermedios, calculados solo con información
    disponible hasta la barra actual (sin desplazamientos negativos
    ni estadísticos sobre toda la serie).
    """
    low = df["low"]
    open_ = df["open"]
    close = df["close"]

    # Mínimo rodante de las últimas n barras (incluida la actual).
    rolling_min_low = low.rolling(window=n, min_periods=n).min()

    # Distancia del mínimo actual al mínimo de la ventana (0 cuando es el propio mínimo).
    dist_to_window_min = low - rolling_min_low

    # Cuerpo de la barra (signo = cierre por encima/por debajo de la apertura).
    body = close - open_

    return pd.DataFrame(
        {
            "rolling_min_low": rolling_min_low,
            "dist_to_window_min": dist_to_window_min,
            "body": body,
        },
        index=df.index,
    )


def generate_signals(df, n, h, g):
    """
    Entradas: mínimo ordinal de las últimas n barras + cierre por encima
    de la apertura, excluyendo la barra de premercado (hora 14, broker)
    y la barra que se extiende más allá del cierre del contado (hora 22).

    Salidas: objetivo de g puntos básicos sobre el cierre, invalidación
    por cierre debajo del mínimo de la barra de entrada, límite de h
    barras en posición, o fin forzoso en la última barra operable de la
    sesión (hora 22) para no cruzar la noche.

    La estructura horaria de la sesión se identifica únicamente a partir
    de la hora de la propia marca temporal de cada barra (dato conocido
    de antemano por el calendario de sesión), nunca a partir del número
    total de barras de la sesión (que solo se conoce al cierre de esta,
    es decir, con información futura).
    """
    low = df["low"]
    open_ = df["open"]
    close = df["close"]

    hours = df.index.hour

    rolling_min_low = low.rolling(window=n, min_periods=n).min()
    is_window_min = (low <= rolling_min_low) & rolling_min_low.notna()
    bullish = close > open_

    # Horas excluidas por calendario (conocidas de antemano, sin mirar al futuro):
    # 14 = barra de premercado (primera barra operable),
    # 22 = barra que se extiende más allá del cierre del contado (última barra operable),
    # 0  = barra de medianoche del bróker si existiera en el instrumento.
    excluded_hours = hours.isin([14, 22, 0])

    entry_cond = (is_window_min & bullish & (~excluded_hours)).to_numpy()

    close_vals = close.to_numpy()
    low_vals = low.to_numpy()
    hour_vals = hours.to_numpy()

    n_bars = len(df)
    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    in_position = False
    entry_price = 0.0
    entry_low = 0.0
    bars_in_trade = 0
    target_mult = 1.0 + (g / 10000.0)

    for i in range(n_bars):
        if in_position:
            bars_in_trade += 1
            c = close_vals[i]
            exit_now = False

            if c >= entry_price * target_mult:
                exit_now = True
            elif c < entry_low:
                exit_now = True
            elif bars_in_trade >= h:
                exit_now = True
            elif hour_vals[i] == 22:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                entry_price = 0.0
                entry_low = 0.0
                bars_in_trade = 0
            continue

        if entry_cond[i]:
            entries[i] = True
            in_position = True
            entry_price = close_vals[i]
            entry_low = low_vals[i]
            bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits