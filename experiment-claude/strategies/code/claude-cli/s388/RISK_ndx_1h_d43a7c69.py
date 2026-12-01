import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "stress_cap": (1.0, 5.0, "float"),
    "lookback": (50, 400, "int"),
    "closing_hour": (12, 23, "int"),
    "opening_hour": (0, 11, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, stress_cap, lookback, closing_hour, opening_hour):
    true_range = _true_range(df)

    # Mediana del rango verdadero sobre las 'lookback' barras cerradas
    # anteriores, incluyendo la barra actual (ya cerrada en el momento
    # de decidir). Solo usa información pasada/presente.
    median_tr = true_range.rolling(window=lookback, min_periods=lookback).median()

    stress_ratio = true_range / median_tr

    # La hora de cada barra es un dato propio de la propia barra (su
    # timestamp de cierre), no información futura. closing_hour y
    # opening_hour son constantes fijas del horario de sesión, no se
    # derivan de ninguna barra posterior.
    bar_hour = pd.Series(df.index.hour, index=df.index)

    is_last_bar_of_day = bar_hour == closing_hour
    is_first_bar_of_day = bar_hour == opening_hour

    out = pd.DataFrame(
        {
            "true_range": true_range,
            "median_true_range": median_tr,
            "stress_ratio": stress_ratio,
            "is_last_bar_of_day": is_last_bar_of_day,
            "is_first_bar_of_day": is_first_bar_of_day,
        },
        index=df.index,
    )
    return out


def generate_signals(df, stress_cap, lookback, closing_hour, opening_hour):
    ind = indicators(df, stress_cap, lookback, closing_hour, opening_hour)

    low_stress = ind["stress_ratio"] <= stress_cap

    entries = (ind["is_last_bar_of_day"] & low_stress).fillna(False)
    exits = ind["is_first_bar_of_day"].fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits