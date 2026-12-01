import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (18, 23, "int"),
    "n_ma": (10, 50, "int"),
    "rango_max": (1.0, 4.0, "float"),
    "atr_period": (10, 30, "int"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, hora_cierre, n_ma, rango_max, atr_period, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Media móvil de tendencia (solo datos pasados y actual, sin centrar)
    ma = close.rolling(window=n_ma, min_periods=n_ma).mean()

    # True Range y ATR, usando únicamente el cierre previo (sin lookahead)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    # Rango de la barra actual expresado como múltiplo del ATR
    bar_range = high - low
    range_ratio = bar_range / atr

    # Hora del timestamp de cada barra (para localizar el cierre americano)
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "ma": ma,
            "atr": atr,
            "bar_range": bar_range,
            "range_ratio": range_ratio,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre, n_ma, rango_max, atr_period, hold_bars):
    ind = indicators(df, hora_cierre, n_ma, rango_max, atr_period, hold_bars)

    close = df["close"]

    is_close_hour = ind["hour"] == hora_cierre
    trend_ok = close > ind["ma"]
    volatility_ok = ind["range_ratio"] <= rango_max

    entries = (is_close_hour & trend_ok & volatility_ok).fillna(False)
    entries = entries.astype(bool)

    # Salida puramente temporal: hold_bars barras después de cada entrada.
    # shift(hold_bars) con periodos positivos solo mira hacia el pasado,
    # por lo que no introduce información futura.
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits