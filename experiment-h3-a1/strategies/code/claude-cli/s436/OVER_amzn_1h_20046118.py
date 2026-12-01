import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "close_loc_max": (0.1, 1.0, "float"),
    "trend_ma": (0, 200, "int"),
    "day_bars_lookback": (3, 10, "int"),
}


def _bar_position_in_day(df):
    # Posicion de la barra dentro de su dia de calendario (0 = primera barra
    # del dia). Se calcula solo con la fecha de la propia barra y las
    # anteriores del mismo dia: no usa ninguna barra futura.
    day_id = pd.Series(df.index.date, index=df.index)
    bar_in_day = day_id.groupby(day_id).cumcount()
    return bar_in_day


def indicators(df, close_loc_max, trend_ma, day_bars_lookback):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    bar_in_day = _bar_position_in_day(df)

    # Rango del dia aproximado con una ventana móvil hacia atrás de
    # day_bars_lookback barras ya cerradas (incluye la actual).
    day_high = high.rolling(window=int(day_bars_lookback), min_periods=1).max()
    day_low = low.rolling(window=int(day_bars_lookback), min_periods=1).min()
    day_range = day_high - day_low

    close_loc = (close - day_low) / day_range.replace(0.0, np.nan)

    if trend_ma and trend_ma > 0:
        trend_ma_value = close.rolling(window=int(trend_ma), min_periods=int(trend_ma)).mean()
    else:
        trend_ma_value = pd.Series(np.nan, index=df.index)

    out = pd.DataFrame(
        {
            "bar_in_day": bar_in_day,
            "day_high": day_high,
            "day_low": day_low,
            "close_loc": close_loc,
            "trend_ma_value": trend_ma_value,
        },
        index=df.index,
    )
    return out


def generate_signals(df, close_loc_max, trend_ma, day_bars_lookback):
    ind = indicators(df, close_loc_max, trend_ma, day_bars_lookback)
    close = df["close"]

    bar_in_day = ind["bar_in_day"]
    close_loc = ind["close_loc"]
    trend_ma_value = ind["trend_ma_value"]

    is_session_close_bar = bar_in_day == (int(day_bars_lookback) - 1)
    is_first_bar_of_day = bar_in_day == 0

    loc_ok = close_loc <= close_loc_max

    if trend_ma and trend_ma > 0:
        trend_ok = close > trend_ma_value
    else:
        trend_ok = pd.Series(True, index=df.index)

    entries = (is_session_close_bar & loc_ok & trend_ok).fillna(False)
    exits = is_first_bar_of_day.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits