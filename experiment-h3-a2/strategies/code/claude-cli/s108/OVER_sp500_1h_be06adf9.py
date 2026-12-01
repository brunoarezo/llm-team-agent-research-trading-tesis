import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_period": (10, 60, "int"),
    "atr_period": (5, 30, "int"),
    "max_range_atr": (1.0, 4.0, "float"),
    "hold_bars": (4, 120, "int"),
    "entry_hour": (0, 23, "int"),
}


def indicators(df, ma_period, atr_period, max_range_atr, hold_bars, entry_hour):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Tendencia: media móvil simple de cierre.
    sma = close.rolling(window=ma_period, min_periods=ma_period).mean()

    # ATR clásico (sin datos futuros: prev_close es shift positivo).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    # Rango acumulado de la sesión en curso (solo pasado + barra actual).
    dates = pd.Series(df.index.date, index=df.index)
    day_high = high.groupby(dates).cummax()
    day_low = low.groupby(dates).cummin()
    day_range = day_high - day_low

    dayofweek = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    # Barra que representa el cierre de contado del viernes americano.
    is_friday_close = ((dayofweek == 4) & (hour == entry_hour)).astype(float)

    trend_ok = (close > sma).astype(float)
    range_ratio = day_range / atr.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "sma": sma,
            "atr": atr,
            "day_range": day_range,
            "range_ratio": range_ratio,
            "is_friday_close": is_friday_close,
            "trend_ok": trend_ok,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_period, atr_period, max_range_atr, hold_bars, entry_hour):
    ind = indicators(df, ma_period, atr_period, max_range_atr, hold_bars, entry_hour)

    close = df["close"]

    is_friday_close = ind["is_friday_close"] > 0.5
    trend_ok = close > ind["sma"]
    range_ok = ind["day_range"] <= (max_range_atr * ind["atr"])

    entries = (is_friday_close & trend_ok & range_ok).fillna(False).astype(bool)

    # Salida hold_bars barras después de cada entrada (desplazamiento hacia
    # adelante de una señal ya conocida: no usa información futura).
    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits