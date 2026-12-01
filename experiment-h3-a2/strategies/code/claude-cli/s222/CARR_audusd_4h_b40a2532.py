import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "range_lookback": (10, 60, "int"),
    "compress_mult": (0.4, 1.0, "float"),
    "ma_n": (10, 60, "int"),
    "exp_mult": (1.2, 3.0, "float"),
    "hold_max": (10, 80, "int"),
}


def _daily_ranges(df):
    # Rango de cada jornada completa (max - min de las barras intradía de ese día)
    day = df.index.normalize()
    daily_high = df["high"].groupby(day).max()
    daily_low = df["low"].groupby(day).min()
    daily_range = daily_high - daily_low
    daily_close = df["close"].groupby(day).last()
    return daily_range, daily_close, day


def indicators(df, range_lookback, compress_mult, ma_n, exp_mult, hold_max):
    daily_range, daily_close, day = _daily_ranges(df)

    # Mediana de rango diario sobre las últimas range_lookback jornadas YA CERRADAS
    daily_range_median = daily_range.rolling(range_lookback, min_periods=range_lookback).median()

    # Media móvil diaria del cierre (sobre jornadas cerradas)
    daily_ma = daily_close.rolling(ma_n, min_periods=ma_n).mean()

    # Desplazamos una jornada para que, al mapear al día siguiente, solo se use
    # información de jornadas ya cerradas (evita lookahead intradía).
    daily_range_prev = daily_range.shift(1)
    daily_range_prev2 = daily_range.shift(2)
    daily_range_median_prev = daily_range_median.shift(1)
    daily_close_prev = daily_close.shift(1)
    daily_ma_prev = daily_ma.shift(1)

    is_compressed_1 = daily_range_prev < (compress_mult * daily_range_median_prev)
    is_compressed_2 = daily_range_prev2 < (compress_mult * daily_range_median_prev)
    two_day_compression = is_compressed_1 & is_compressed_2
    close_above_ma = daily_close_prev > daily_ma_prev

    daily_setup = (two_day_compression & close_above_ma).astype(float)

    # Mapeamos indicadores diarios (ya basados solo en días cerrados) a cada barra intradía
    setup_by_bar = day.map(daily_setup).astype(float)
    range_median_by_bar = day.map(daily_range_median_prev)
    close_above_ma_by_bar = day.map(close_above_ma.astype(float))

    # Detecta la primera barra de cada jornada (para la entrada)
    is_first_bar_of_day = pd.Series(day, index=df.index).ne(pd.Series(day, index=df.index).shift(1))
    is_first_bar_of_day.iloc[0] = True

    # Indicadores de barra para la salida: rango de barra y su mediana reciente
    bar_range = df["high"] - df["low"]
    bar_range_median = bar_range.rolling(range_lookback, min_periods=range_lookback).median().shift(1)
    range_expansion_ratio = bar_range / bar_range_median

    out = pd.DataFrame(index=df.index)
    out["daily_range_prev"] = daily_range_prev.reindex(day.values).values if False else day.map(daily_range_prev)
    out["daily_range_median_prev"] = range_median_by_bar
    out["daily_setup"] = setup_by_bar
    out["close_above_ma"] = close_above_ma_by_bar
    out["is_first_bar_of_day"] = is_first_bar_of_day.astype(float)
    out["bar_range"] = bar_range
    out["bar_range_median"] = bar_range_median
    out["range_expansion_ratio"] = range_expansion_ratio

    return out


def generate_signals(df, range_lookback, compress_mult, ma_n, exp_mult, hold_max):
    ind = indicators(df, range_lookback, compress_mult, ma_n, exp_mult, hold_max)

    entries = (
        (ind["daily_setup"] == 1.0)
        & (ind["is_first_bar_of_day"] == 1.0)
    ).fillna(False)

    expansion_exit = (ind["range_expansion_ratio"] > exp_mult).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.values)
    expansion_values = expansion_exit.values

    for start_pos in entry_positions:
        limit = min(n - 1, start_pos + hold_max)
        exit_pos = None
        for pos in range(start_pos + 1, limit + 1):
            if expansion_values[pos]:
                exit_pos = pos
                break
        if exit_pos is None:
            exit_pos = limit
        exits.iloc[exit_pos] = True

    return entries, exits