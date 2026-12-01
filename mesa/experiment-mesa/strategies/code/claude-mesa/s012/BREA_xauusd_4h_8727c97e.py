import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (10, 80, "int"),
    "ratio": (2.0, 7.0, "float"),
}


def indicators(df, n, ratio):
    n = int(n)
    m = max(6, int(round(n / ratio)))

    # Techo de ruptura: máximo de los máximos de las n barras ANTERIORES a t
    # (shift(1) para no incluir la barra actual, que es la que evalúa la ruptura).
    upper_n = df["high"].rolling(window=n, min_periods=n).max().shift(1)

    # Piso de salida: mínimo de los mínimos de las m barras anteriores a t,
    # con m atado a n por la razón ratio (sin parámetro de salida libre).
    lower_m = df["low"].rolling(window=m, min_periods=m).min().shift(1)

    dist_to_upper = df["close"] - upper_n
    dist_to_lower = df["close"] - lower_m

    out = pd.DataFrame(
        {
            "upper_n": upper_n,
            "lower_m": lower_m,
            "dist_to_upper": dist_to_upper,
            "dist_to_lower": dist_to_lower,
            "m": float(m),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, ratio):
    ind = indicators(df, n, ratio)

    is_midnight = pd.Series(df.index.hour == 0, index=df.index)

    # --- Entrada ---
    # Ruptura del techo de las n barras previas, ejecutada al cierre de la
    # barra t. Si t es la barra de las 00:00, la señal se descarta (no se
    # arrastra a otra barra): no hay regla definida para esa barra.
    raw_entry = df["close"] > ind["upper_n"]
    entries = raw_entry & (~is_midnight)
    entries = entries.fillna(False)

    # --- Salida ---
    # Ruptura del piso de las m barras previas (m atado a n vía ratio),
    # ejecutada al cierre de la barra en que se cumple. Si esa barra es la
    # de las 00:00 (no operable), la salida se traslada al cierre de la
    # primera barra operable siguiente (la siguiente barra en la serie,
    # que en 4h nunca vuelve a ser medianoche el mismo día).
    raw_exit = df["close"] < ind["lower_m"]
    raw_exit = raw_exit.fillna(False)

    exit_blocked_at_midnight = raw_exit & is_midnight
    exits = raw_exit & (~is_midnight)

    # La señal bloqueada en la barra de medianoche se reubica en la barra
    # siguiente (shift hacia adelante en el tiempo usando únicamente
    # información ya conocida en ese instante: la señal de la barra pasada).
    deferred_exit = exit_blocked_at_midnight.shift(1, fill_value=False)
    exits = (exits | deferred_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits