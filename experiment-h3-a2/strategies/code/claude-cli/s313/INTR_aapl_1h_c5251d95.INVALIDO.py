import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_offset": (1, 4, "int"),      # nº de barras antes del cierre de sesión en las que se vigila la entrada
    "weak_k": (0.1, 2.0, "float"),      # umbral: retorno intradía viernes < weak_k * std diaria
    "vol_lookback": (20, 90, "int"),    # nº de sesiones para la std de retornos diarios
    "hold_overnight": (0, 1, "int"),    # 0 = salir al cierre del viernes, 1 = mantener hasta el 1er cierre de la sesión siguiente
}


def _session_structure(df):
    """Estructura de sesión derivada solo de las marcas de tiempo (conocidas de antemano),
    nunca de precios futuros."""
    day = pd.Series(df.index, index=df.index)
    day = day.dt.normalize()

    bars_from_end = df.groupby(day).cumcount(ascending=False)
    bars_from_start = df.groupby(day).cumcount(ascending=True)
    is_session_last_bar = bars_from_end == 0
    is_session_first_bar = bars_from_start == 0

    return day, bars_from_end, is_session_first_bar, is_session_last_bar


def _daily_series(df, day, is_session_last_bar, vol_lookback):
    daily_last = df.loc[is_session_last_bar, "close"].copy()
    daily_last.index = day.loc[is_session_last_bar]
    daily_last = daily_last.sort_index()

    prev_session_close = daily_last.shift(1)

    session_dow = pd.Series(daily_last.index.dayofweek, index=daily_last.index)
    prev_was_friday = session_dow.shift(1) == 4

    daily_returns = daily_last.pct_change()
    rolling_std = daily_returns.rolling(vol_lookback, min_periods=vol_lookback).std()
    rolling_std = rolling_std.shift(1)  # solo información hasta la sesión anterior

    return prev_session_close, rolling_std, prev_was_friday


def indicators(df, entry_offset, weak_k, vol_lookback, hold_overnight):
    day, bars_from_end, is_session_first_bar, is_session_last_bar = _session_structure(df)

    prev_session_close, rolling_std, prev_was_friday = _daily_series(
        df, day, is_session_last_bar, vol_lookback
    )

    prev_close_mapped = day.map(prev_session_close)
    vol_mapped = day.map(rolling_std)
    prev_was_friday_mapped = day.map(prev_was_friday).fillna(False).astype(bool)

    session_return = df["close"] / prev_close_mapped - 1.0
    # retorno de la sesión de viernes "ya materializado" hasta la barra anterior
    session_return_so_far = session_return.shift(1)

    is_friday = day.dt.dayofweek == 4

    threshold = weak_k * vol_mapped

    out = pd.DataFrame(index=df.index)
    out["bars_from_session_end"] = bars_from_end.astype(float)
    out["is_friday"] = is_friday.astype(float)
    out["session_return_so_far"] = session_return_so_far
    out["daily_vol_lookback"] = vol_mapped
    out["entry_threshold"] = threshold
    out["is_session_last_bar"] = is_session_last_bar.astype(float)
    out["is_session_first_bar"] = is_session_first_bar.astype(float)
    out["prev_session_was_friday"] = prev_was_friday_mapped.astype(float)

    return out


def generate_signals(df, entry_offset, weak_k, vol_lookback, hold_overnight):
    day, bars_from_end, is_session_first_bar, is_session_last_bar = _session_structure(df)

    prev_session_close, rolling_std, prev_was_friday = _daily_series(
        df, day, is_session_last_bar, vol_lookback
    )

    prev_close_mapped = day.map(prev_session_close)
    vol_mapped = day.map(rolling_std)
    prev_was_friday_mapped = day.map(prev_was_friday).fillna(False).astype(bool)

    session_return = df["close"] / prev_close_mapped - 1.0
    session_return_so_far = session_return.shift(1)

    is_friday = (day.dt.dayofweek == 4)

    in_window = (bars_from_end < entry_offset) & (bars_from_end >= 0)

    condition = session_return_so_far < (weak_k * vol_mapped)

    entries = (
        is_friday
        & in_window
        & condition.fillna(False)
        & vol_mapped.notna()
        & session_return_so_far.notna()
    )
    entries = entries.fillna(False).astype(bool)

    exits_same_session = (is_friday & is_session_last_bar).fillna(False)
    exits_next_open = (is_session_first_bar & prev_was_friday_mapped).fillna(False)

    if hold_overnight >= 1:
        exits = exits_next_open
    else:
        exits = exits_same_session

    exits = exits.fillna(False).astype(bool)

    return entries, exits