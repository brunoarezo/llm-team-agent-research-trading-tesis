import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_londres": (5, 11, "int"),     # hora (según índice) de la barra de apertura europea
    "mult_rango": (0.5, 2.5, "float"),  # umbral de rango de la barra de apertura vs ATR
    "atr_n": (5, 30, "int"),            # nº de barras para el ATR
    "hold_bars": (2, 8, "int"),         # barras que se mantiene la posición
}


def indicators(df, hora_londres, mult_rango, atr_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    rng = high - low
    ret = close / open_ - 1.0
    close_pos = (close - low) / rng.replace(0.0, np.nan)

    hour = pd.Series(df.index.hour, index=df.index)
    is_open_bar = (hour == hora_londres)

    # low de la barra de apertura de Londres, propagado hacia adelante solo
    # con información ya conocida (bfill/interpolate NO se usan)
    opening_low = low.where(is_open_bar).ffill()

    out = pd.DataFrame(
        {
            "ret_open_bar": ret,
            "range_open_bar": rng,
            "atr": atr,
            "close_pos_open_bar": close_pos,
            "is_open_bar": is_open_bar.astype(float),
            "opening_low": opening_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_londres, mult_rango, atr_n, hold_bars):
    ind = indicators(df, hora_londres, mult_rango, atr_n, hold_bars)

    hour = pd.Series(df.index.hour, index=df.index)
    prev_hour = hour.shift(1)

    # Todas las magnitudes de la barra de apertura se leen ya CERRADAS,
    # desplazadas una posición para evaluarlas en la barra siguiente.
    prev_ret = ind["ret_open_bar"].shift(1)
    prev_range = ind["range_open_bar"].shift(1)
    prev_atr = ind["atr"].shift(1)
    prev_close_pos = ind["close_pos_open_bar"].shift(1)

    cond_es_barra_apertura = prev_hour == hora_londres
    cond_alcista = prev_ret > 0
    cond_desplazamiento = prev_range > (mult_rango * prev_atr)
    cond_tercio_superior = prev_close_pos > (2.0 / 3.0)

    entries = (
        cond_es_barra_apertura
        & cond_alcista
        & cond_desplazamiento
        & cond_tercio_superior
    )
    entries = entries.fillna(False)

    # Salida por tiempo: hold_bars barras después de la entrada.
    time_exit = entries.shift(hold_bars, fill_value=False)

    # Salida anticipada: el precio revierte por completo el desplazamiento,
    # cerrando por debajo del mínimo de la barra de apertura de Londres.
    price_exit = (df["close"] < ind["opening_low"]).fillna(False)

    # No cruzar el tramo nocturno: cierre forzoso al final de la sesión
    # europea (fijo, no es parámetro libre de tamaño de posición).
    session_close_hour = 16
    session_exit = hour >= session_close_hour

    exits = (time_exit | price_exit | session_exit).fillna(False)

    return entries, exits