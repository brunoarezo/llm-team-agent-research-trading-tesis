import pandas as pd
import numpy as np
import math

# Apertura de Tokio: 09:00 JST == 00:00 UTC durante todo el año (Japón no
# aplica horario de verano). Se asume que el índice de df viene en UTC, la
# convención habitual de los datasets FX intradía. Es un hecho estructural
# del calendario de sesiones, no un parámetro de calibración: por eso queda
# fijo y no entra en PARAM_SPACE.
TOKYO_OPEN_HOUR = 0

PARAM_SPACE = {
    "us_bars": (4, 16, "int"),          # ventana (en barras 1h) del retorno de la sesión americana previa
    "hold_bars": (3, 12, "int"),        # barras hasta el cierre forzoso (aprox. apertura de Londres)
    "pct_window_days": (100, 400, "int"),  # historia (en días) usada para el percentil de ret_us
    "pct_threshold": (0.70, 0.99, "float"),  # percentil superior que excluye días de pánico
}


def indicators(df, us_bars, hold_bars, pct_window_days, pct_threshold):
    close = df["close"]
    log_close = np.log(close)

    # Retorno de la sesión americana previa, medido sobre barras ya cerradas
    # antes de la apertura de Tokio: close de la última barra cerrada antes
    # de Tokio (shift(1)) menos close de hace us_bars barras adicionales.
    ret_us = log_close.shift(1) - log_close.shift(1 + us_bars)

    # Umbral = percentil pct_threshold de la historia de ret_us, calculado
    # con una ventana móvil de pct_window_days*24 barras (solo pasado,
    # rolling() estándar es trailing y ret_us ya solo usa barras cerradas).
    window_bars = max(pct_window_days * 24, us_bars + 2)
    min_periods = max(20, window_bars // 5)
    ret_us_threshold = ret_us.rolling(window=window_bars, min_periods=min_periods).quantile(pct_threshold)

    hour_of_day = pd.Series(df.index.hour, index=df.index)

    return pd.DataFrame(
        {
            "ret_us": ret_us,
            "ret_us_threshold": ret_us_threshold,
            "hour_of_day": hour_of_day,
        },
        index=df.index,
    )


def generate_signals(df, us_bars, hold_bars, pct_window_days, pct_threshold):
    ind = indicators(df, us_bars, hold_bars, pct_window_days, pct_threshold)

    is_tokyo_open = ind["hour_of_day"] == TOKYO_OPEN_HOUR
    ret_positive = ind["ret_us"] > 0
    ret_below_panic_pct = ind["ret_us"] < ind["ret_us_threshold"]

    entries = (is_tokyo_open & ret_positive & ret_below_panic_pct).fillna(False)
    entries = entries.astype(bool)

    # Salida hold_bars barras después de la entrada (aprox. apertura de
    # Londres). Con TOKYO_OPEN_HOUR=0 y hold_bars<=12, el cierre cae siempre
    # dentro de la misma jornada, sin cruzar hacia la sesión europea.
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits