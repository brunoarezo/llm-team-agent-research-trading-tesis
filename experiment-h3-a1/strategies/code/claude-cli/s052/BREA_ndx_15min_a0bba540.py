import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "or_bars": (2, 8, "int"),
    "min_range_atr": (0.3, 2.5, "float"),
    "atr_n": (7, 30, "int"),
    "hold_bars": (5, 40, "int"),
}


def _session_id(index):
    # Un identificador por día de sesión (asume índice datetime, timezone del feed).
    return index.normalize()


def indicators(df, or_bars, min_range_atr, atr_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    session = _session_id(df.index)

    # Posición de la barra dentro de la sesión (0 = primera barra de la sesión).
    bar_pos = session.to_series(index=df.index).groupby(session).cumcount()
    bar_pos = pd.Series(bar_pos.values, index=df.index)

    # True Range y ATR, calculados solo con barras ya cerradas (shift(1) en el close previo).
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

    # Máximo y mínimo de las primeras `or_bars` barras de cada sesión.
    is_or_bar = bar_pos < or_bars
    or_high_raw = high.where(is_or_bar)
    or_low_raw = low.where(is_or_bar)

    grp = session
    or_high_cum = or_high_raw.groupby(grp).cummax()
    or_low_cum = or_low_raw.groupby(grp).cummin()
    # Propagar hacia adelante dentro de cada sesión el último valor conocido del rango
    # (una vez completadas las or_bars barras, queda fijo el resto de la sesión).
    or_high = or_high_cum.groupby(grp).ffill()
    or_low = or_low_cum.groupby(grp).ffill()

    range_width = or_high - or_low
    # ATR de referencia: el vigente en el momento en que el rango de apertura queda definido
    # (barra or_bars - 1), propagado el resto de la sesión.
    atr_at_or = atr.where(bar_pos == (or_bars - 1))
    atr_ref = atr_at_or.groupby(grp).ffill()

    # El rango solo es "operable" una vez completadas las or_bars barras y el ATR de referencia existe.
    range_ready = (bar_pos >= or_bars) & atr_ref.notna() & range_width.notna()

    range_valid = range_ready & (range_width >= (min_range_atr * atr_ref))

    out = pd.DataFrame(
        {
            "or_high": or_high,
            "or_low": or_low,
            "range_width": range_width,
            "atr": atr,
            "atr_ref": atr_ref,
            "bar_pos": bar_pos.astype(float),
            "range_ready": range_ready.astype(float),
            "range_valid": range_valid.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, or_bars, min_range_atr, atr_n, hold_bars):
    close = df["close"]
    session = _session_id(df.index)

    ind = indicators(df, or_bars, min_range_atr, atr_n, hold_bars)
    or_high = ind["or_high"]
    or_low = ind["or_low"]
    range_valid = ind["range_valid"] > 0.5
    bar_pos = ind["bar_pos"]

    # Solo se permite una entrada por sesión: la primera barra (tras el rango) que
    # cierra por encima del máximo del rango, con rango válido.
    breakout_up = range_valid & (close > or_high)

    is_first_break = breakout_up & (~breakout_up.groupby(session).cumsum().shift(1).groupby(session).transform(lambda s: (s > 0).any()) if False else True)
    # Implementación explícita y clara del "primera vez por sesión":
    prior_break_count = breakout_up.groupby(session).cumsum() - breakout_up.astype(int)
    entries = breakout_up & (prior_break_count == 0)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    session_arr = session.values
    or_low_arr = or_low.values
    close_arr = close.values
    entries_arr = entries.values
    bar_pos_arr = bar_pos.values

    in_position = False
    entry_idx = -1
    entry_session = None

    for i in range(n):
        if in_position:
            same_session = session_arr[i] == entry_session
            last_bar_of_session = (not same_session) or (
                i == n - 1
            ) or (session_arr[i] != session_arr[i + 1] if i + 1 < n else True)

            stop_hit = same_session and (close_arr[i] < or_low_arr[i])
            held_enough = (i - entry_idx) >= hold_bars

            if (not same_session) or stop_hit or held_enough or last_bar_of_session:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_session = None
                # Si el cambio de sesión ocurrió porque ya cambiamos de día,
                # no se evalúa nueva entrada en esta misma barra (se recalcula abajo si aplica).

        if (not in_position) and entries_arr[i] and bar_pos_arr[i] >= or_bars:
            in_position = True
            entry_idx = i
            entry_session = session_arr[i]

    entries = entries & (~exits)
    return entries, exits