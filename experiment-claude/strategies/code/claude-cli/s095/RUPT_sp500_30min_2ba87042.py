import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mult_rango": (0.3, 2.0, "float"),
    "atr_n": (5, 30, "int"),
    "tendencia_n": (10, 120, "int"),
    "n_barras_ventana": (1, 8, "int"),
}

# Horas fijas de calendario (UTC, barras de 30min alineadas a :00/:30)
NIGHT_START_MIN = 0            # 00:00 apertura sesion asiatica
US_OPEN_MIN = 13 * 60 + 30     # 13:30 apertura del efectivo US
US_CLOSE_MIN = 20 * 60         # 20:00 cierre del efectivo US
BAR_MINUTES = 30


def _minute_of_day(df):
    idx = df.index
    return idx.hour * 60 + idx.minute


def _day_key(df):
    return df.index.normalize()


def _night_range(df):
    """Maximo y minimo de la sesion nocturna (00:00 -> barra previa a 13:30),
    calculados de forma causal (cummax/cummin dentro del dia) y propagados
    hacia adelante durante el resto del dia."""
    day = _day_key(df)
    minute = _minute_of_day(df)
    night_mask = (minute >= NIGHT_START_MIN) & (minute < US_OPEN_MIN)

    high_raw = df["high"].where(night_mask)
    low_raw = df["low"].where(night_mask)

    night_high = high_raw.groupby(day).cummax()
    night_high = night_high.groupby(day).ffill()

    night_low = low_raw.groupby(day).cummin()
    night_low = night_low.groupby(day).ffill()

    return night_high, night_low


def _atr_daily_causal(df, atr_n):
    """ATR diario (rango verdadero) calculado sobre dias COMPLETOS anteriores.
    Se usa shift(1) sobre el ATR diario para que el dia D solo vea
    informacion hasta el cierre del dia D-1 (sin fuga de datos intradia)."""
    day = _day_key(df)
    daily_high = df["high"].groupby(day).max()
    daily_low = df["low"].groupby(day).min()
    daily_close = df["close"].groupby(day).last()
    prev_close = daily_close.shift(1)

    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_close).abs(),
            (daily_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_prev = atr.shift(1)  # solo dias ya cerrados antes de "hoy"

    day_series = pd.Series(day, index=df.index)
    return day_series.map(atr_prev)


def indicators(df, mult_rango, atr_n, tendencia_n, n_barras_ventana):
    night_high, night_low = _night_range(df)
    night_range = night_high - night_low
    atr_daily = _atr_daily_causal(df, atr_n)
    trend_ma = df["close"].rolling(tendencia_n, min_periods=tendencia_n).mean()

    minute = _minute_of_day(df)
    window_end = US_OPEN_MIN + n_barras_ventana * BAR_MINUTES
    in_open_window = ((minute >= US_OPEN_MIN) & (minute < window_end)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["night_high"] = night_high
    out["night_low"] = night_low
    out["night_range"] = night_range
    out["atr_daily"] = atr_daily
    out["trend_ma"] = trend_ma
    out["in_open_window"] = in_open_window
    return out


def generate_signals(df, mult_rango, atr_n, tendencia_n, n_barras_ventana):
    ind = indicators(df, mult_rango, atr_n, tendencia_n, n_barras_ventana)
    day = _day_key(df)
    minute = _minute_of_day(df)

    open_window = ind["in_open_window"] > 0.5
    breakout = df["close"] > ind["night_high"]
    narrow_range = ind["night_range"] < (mult_rango * ind["atr_daily"])
    trend_ok = df["close"] > ind["trend_ma"]

    raw_signal = open_window & breakout & narrow_range & trend_ok
    raw_signal = raw_signal.fillna(False)

    # Solo la PRIMERA barra del dia que cumple todas las condiciones dispara entrada
    first_of_day = raw_signal.groupby(day).cumsum() == 1
    entries = (raw_signal & first_of_day).fillna(False)

    # Salida: cierre del efectivo US, o stop en el minimo del rango nocturno
    time_exit = minute >= US_CLOSE_MIN
    stop_exit = (df["low"] <= ind["night_low"]) & (minute >= US_OPEN_MIN)
    stop_exit = stop_exit.fillna(False)

    exits = (time_exit | stop_exit).fillna(False)

    return entries, exits