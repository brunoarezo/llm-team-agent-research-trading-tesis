import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "stress_ret": (0.005, 0.05, "float"),
    "stress_range": (1.0, 4.0, "float"),
    "lookback": (10, 60, "int"),
    "hour_lookback": (10, 60, "int"),
}


def _daily_session_stats(df):
    day = df.index.normalize()
    close = df["close"]
    high = df["high"]
    low = df["low"]
    hour = pd.Series(df.index.hour, index=df.index)

    daily_close = close.groupby(day).last()
    daily_high = high.groupby(day).max()
    daily_low = low.groupby(day).min()
    daily_last_hour = hour.groupby(day).last()

    daily_range_ratio = (daily_high - daily_low) / daily_close

    return day, daily_close, daily_range_ratio, daily_last_hour


def indicators(df, stress_ret, stress_range, lookback, hour_lookback):
    day, daily_close, daily_range_ratio, daily_last_hour = _daily_session_stats(df)
    day_series = pd.Series(day, index=df.index)

    # Todo lo que sigue usa SOLO sesiones ya cerradas: se desplaza (shift)
    # a nivel diario antes de mapear de vuelta a las barras intradía, por lo
    # que ninguna barra del día D ve datos del propio día D todavia en curso.
    prev_close_d = daily_close.shift(1)
    prev2_close_d = daily_close.shift(2)
    prev_session_return_d = prev_close_d / prev2_close_d - 1.0

    prev_session_range_d = daily_range_ratio.shift(1)
    median_range_d = prev_session_range_d.rolling(
        lookback, min_periods=max(5, lookback // 2)
    ).median()

    # Hora de cierre esperada de la sesión, estimada SOLO con sesiones
    # previas ya completas (mediana movil sobre la hora de la ultima barra
    # de cada dia historico, desplazada un dia).
    expected_last_hour_d = daily_last_hour.shift(1).rolling(
        hour_lookback, min_periods=max(5, hour_lookback // 2)
    ).median()

    prev_session_return = day_series.map(prev_session_return_d)
    prev_session_range = day_series.map(prev_session_range_d)
    median_range = day_series.map(median_range_d)
    expected_last_hour = day_series.map(expected_last_hour_d).round()

    hour_of_bar = pd.Series(df.index.hour, index=df.index).astype(float)

    is_first_bar = (day_series != day_series.shift(1)).astype(float)

    is_last_bar = (hour_of_bar == expected_last_hour).astype(float)
    is_last_bar = is_last_bar.where(expected_last_hour.notna(), 0.0)

    out = pd.DataFrame(
        {
            "prev_session_return": prev_session_return,
            "prev_session_range": prev_session_range,
            "median_range": median_range,
            "expected_last_hour": expected_last_hour,
            "hour_of_bar": hour_of_bar,
            "is_first_bar_of_session": is_first_bar,
            "is_last_bar_of_session": is_last_bar,
        },
        index=df.index,
    )

    return out


def generate_signals(df, stress_ret, stress_range, lookback, hour_lookback):
    ind = indicators(df, stress_ret, stress_range, lookback, hour_lookback)

    is_last_bar = ind["is_last_bar_of_session"] > 0.5
    is_first_bar = ind["is_first_bar_of_session"] > 0.5

    not_stressed_return = ind["prev_session_return"] > -stress_ret
    not_stressed_range = ind["prev_session_range"] <= (stress_range * ind["median_range"])

    valid = ind["prev_session_return"].notna() & ind["median_range"].notna()

    entries = (is_last_bar & not_stressed_return & not_stressed_range & valid).fillna(False)

    exits = is_first_bar.fillna(False)
    exits.iloc[0] = False

    return entries, exits