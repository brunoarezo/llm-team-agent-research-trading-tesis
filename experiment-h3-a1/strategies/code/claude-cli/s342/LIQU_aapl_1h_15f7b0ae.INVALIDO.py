import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "range_mult": (0.5, 2.0, "float"),
    "lookback_bars": (50, 300, "int"),
    "hold_bars": (1, 5, "int"),
}


def indicators(df, range_mult, lookback_bars, hold_bars):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # --- Límites de sesión declarados por la hora de la barra, NUNCA
    # inferidos comparando con la barra siguiente (eso usaría información
    # futura). Se asume barra horaria con timestamp en el inicio del
    # intervalo: 09:00 = primera barra de la sesión regular (09:30-10:30),
    # 15:00 = última barra completa (15:00/15:30-16:00).
    hour = df.index.hour
    is_first_bar_of_day = pd.Series(hour == 9, index=df.index)
    is_last_bar_of_day = pd.Series(hour == 15, index=df.index)

    # Apertura de la primera barra del día, propagada hacia adelante SOLO
    # con información ya conocida (ffill avanza desde el pasado hacia el
    # presente, nunca al revés).
    day_open = open_.where(is_first_bar_of_day).ffill()

    # Cierre de la barra previa (última barra ya cerrada antes de la actual).
    prev_close = close.shift(1)

    # Rango verdadero de cada barra, usando solo el cierre anterior.
    prev_close_for_tr = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close_for_tr).abs(),
            (low - prev_close_for_tr).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Suma del rango verdadero de las últimas 3 barras cerradas (ventana
    # retrospectiva que termina en la barra actual, sin mirar al futuro).
    tr3 = tr.rolling(3).sum()

    # Mediana histórica de ese rango de 3 barras sobre una ventana pasada
    # (rolling sin center=True: solo usa barras anteriores o la actual).
    tr3_median = tr3.rolling(lookback_bars).median()

    # Señal de día negativo ya materializado (continua, antes de umbralizar).
    day_negative_gap = day_open - prev_close

    out = pd.DataFrame(
        {
            "day_open": day_open,
            "prev_close": prev_close,
            "day_negative_gap": day_negative_gap,
            "tr": tr,
            "tr3": tr3,
            "tr3_median": tr3_median,
            "tr3_threshold": tr3_median * range_mult,
            "is_first_bar_of_day": is_first_bar_of_day.astype(float),
            "is_last_bar_of_day": is_last_bar_of_day.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, range_mult, lookback_bars, hold_bars):
    ind = indicators(df, range_mult, lookback_bars, hold_bars)

    is_last_bar_of_day = ind["is_last_bar_of_day"] > 0.5
    day_negative = ind["day_negative_gap"] > 0  # prev_close < day_open
    range_ok = ind["tr3"] > ind["tr3_threshold"]

    entries = (is_last_bar_of_day & day_negative & range_ok).fillna(False)

    # Salida fija: hold_bars barras después de la entrada (hold de 1 barra
    # tras el cierre negativo por defecto; sirve a la vez como salida de
    # seguridad si se amplía el hold).
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits