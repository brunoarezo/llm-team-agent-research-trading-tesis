import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_cuartil": (0.10, 0.40, "float"),
    "umbral_recuperacion": (0.35, 0.65, "float"),
    "dias_lookback": (10, 40, "int"),
    "atr_period": (10, 40, "int"),
    "atr_mult": (0.2, 1.5, "float"),
}

LONDON_START_HOUR = 7   # inicio de la sesión de Londres
LONDON_END_HOUR = 12    # última barra horaria de la sesión (07:00-13:00)
NY_OPEN_HOUR = 13        # barra de entrada (13:00-14:00, apertura de NY)
NY_CLOSE_HOUR = 20       # barra de salida forzada (20:00-21:00)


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


def indicators(df, umbral_cuartil, umbral_recuperacion, dias_lookback, atr_period, atr_mult):
    idx = df.index
    hour = idx.hour
    day = idx.normalize()

    morning_mask = (hour >= LONDON_START_HOUR) & (hour <= LONDON_END_HOUR)

    # Rango de la sesión de Londres: se agrega por día usando SOLO las barras
    # de la mañana (07:00-13:00 UTC), nunca barras posteriores.
    morning_high = df["high"].where(morning_mask)
    morning_low = df["low"].where(morning_mask)

    daily_high = morning_high.groupby(day).max()
    daily_low = morning_low.groupby(day).min()
    daily_range = daily_high - daily_low

    # Mediana de los rangos de Londres de los `dias_lookback` días PREVIOS
    # (shift(1) excluye el día en curso: se compara contra historial real).
    daily_range_median = daily_range.shift(1).rolling(dias_lookback, min_periods=5).median()

    # Se expande cada valor diario a todas las barras de ese día.
    london_high = pd.Series(day.map(daily_high), index=idx)
    london_low = pd.Series(day.map(daily_low), index=idx)
    london_range = pd.Series(day.map(daily_range), index=idx)
    range_median = pd.Series(day.map(daily_range_median), index=idx)

    london_mid = london_low + umbral_recuperacion * (london_high - london_low)
    quartile_level = london_low + umbral_cuartil * (london_high - london_low)

    tr = _true_range(df)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    stop_level = london_low - atr_mult * atr

    # La sesión de Londres solo queda "confirmada" a partir de la barra de
    # apertura de Nueva York (13:00 UTC). Antes de esa hora se anula
    # explícitamente para no dar la falsa impresión de que se usa
    # información que todavía no ha ocurrido dentro del día.
    confirmed = hour >= NY_OPEN_HOUR
    london_high = london_high.where(confirmed)
    london_low = london_low.where(confirmed)
    london_range = london_range.where(confirmed)
    range_median = range_median.where(confirmed)
    london_mid = london_mid.where(confirmed)
    quartile_level = quartile_level.where(confirmed)
    stop_level = stop_level.where(confirmed)

    out = pd.DataFrame(
        {
            "london_high": london_high,
            "london_low": london_low,
            "london_range": london_range,
            "range_median": range_median,
            "london_mid": london_mid,
            "quartile_level": quartile_level,
            "atr": atr,
            "stop_level": stop_level,
        },
        index=idx,
    )
    return out


def generate_signals(df, umbral_cuartil, umbral_recuperacion, dias_lookback, atr_period, atr_mult):
    ind = indicators(df, umbral_cuartil, umbral_recuperacion, dias_lookback, atr_period, atr_mult)
    hour = df.index.hour

    is_entry_bar = hour == NY_OPEN_HOUR
    is_window_bar = (hour > NY_OPEN_HOUR) & (hour <= NY_CLOSE_HOUR)

    valid = ind["london_high"].notna() & ind["london_low"].notna() & ind["range_median"].notna()

    entries = (
        is_entry_bar
        & valid
        & (df["close"] < ind["quartile_level"])
        & (ind["london_range"] > ind["range_median"])
    )
    entries = entries.fillna(False).astype(bool)

    recuperacion = df["close"] >= ind["london_mid"]
    stop = df["low"] < ind["stop_level"]
    forced_close = hour == NY_CLOSE_HOUR

    exits = is_window_bar & valid & (recuperacion | stop | forced_close)
    exits = exits.fillna(False).astype(bool)

    return entries, exits