import pandas as pd
import numpy as np

# Estructura fija de la sesión: 2h por barra sobre la sesión de contado
# (~6.5h NYSE), típicamente 4 barras por día (la última cierra la sesión).
# Es una constante estructural del calendario, no un parámetro ajustable,
# y no depende de datos futuros: solo cuenta barras ya vistas dentro del día.
SESSION_BARS = 4

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "vol_max": (0.003, 0.03, "float"),
    "trend_n": (10, 200, "int"),
}


def _bar_position(df):
    # Posición (0-indexada) de cada barra dentro de su día calendario,
    # contando solo barras ya vistas hasta el momento actual (causal).
    day_id = pd.Series(df.index.date, index=df.index)
    bar_pos = df.groupby(day_id).cumcount()
    return bar_pos


def indicators(df, atr_n, vol_max, trend_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_norm = atr / close

    sma_trend = close.rolling(window=trend_n, min_periods=trend_n).mean()

    bar_pos = _bar_position(df)
    is_first_of_day = (bar_pos == 0)
    is_last_of_day = (bar_pos == (SESSION_BARS - 1))

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_norm"] = atr_norm
    out["sma_trend"] = sma_trend
    out["bar_pos"] = bar_pos
    out["is_first_of_day"] = is_first_of_day
    out["is_last_of_day"] = is_last_of_day
    return out


def generate_signals(df, atr_n, vol_max, trend_n):
    ind = indicators(df, atr_n, vol_max, trend_n)
    close = df["close"]

    vol_ok = ind["atr_norm"] < vol_max
    trend_ok = close > ind["sma_trend"]

    entries = ind["is_last_of_day"] & vol_ok & trend_ok
    exits = ind["is_first_of_day"]

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits