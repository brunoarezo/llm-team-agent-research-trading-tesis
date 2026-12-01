import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_win": (30, 400, "int"),
    "gap_min": (0.05, 0.6, "float"),
    "stop_mult": (0.4, 2.0, "float"),
    "hold_max": (5, 80, "int"),
}


def _session_id(index):
    # Cada sesion de contado agrupa las barras intradia de 2h de un mismo dia.
    return pd.Series(index.date, index=index)


def indicators(df, trend_win, gap_min, stop_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    sess = _session_id(df.index)

    # Cierre de la ultima barra de la sesion anterior, propagado a toda la sesion actual.
    last_close_per_session = close.groupby(sess).last()
    prev_session_close_by_sess = last_close_per_session.shift(1)
    prev_session_close = sess.map(prev_session_close_by_sess).astype(float)
    prev_session_close.index = df.index

    # Apertura de la primera barra de cada sesion, propagada a toda la sesion.
    first_open_per_session = open_.groupby(sess).first()
    session_open = sess.map(first_open_per_session).astype(float)
    session_open.index = df.index

    # ATR de 50 barras (Wilder simplificado con media simple), sobre barras cerradas.
    prev_close_bar = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close_bar).abs(),
            (low - prev_close_bar).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr50 = tr.rolling(50, min_periods=50).mean()

    # Media simple de los ultimos trend_win cierres (barras cerradas, incluye la actual al cierre).
    trend_ma = close.rolling(trend_win, min_periods=trend_win).mean()

    # Hueco alcista de apertura de sesion vs cierre de sesion anterior.
    gap_size = session_open - prev_session_close
    gap_threshold = gap_min * atr50
    had_gap_up = gap_size > gap_threshold

    # Minimo acumulado desde el inicio de la sesion hasta la barra actual (incluida).
    low_grouped = low.groupby(sess)
    running_session_low = low_grouped.cummin()

    # Hueco no rellenado: el minimo acumulado de la sesion sigue por encima del cierre previo.
    gap_unfilled = running_session_low > prev_session_close

    # Posicion de la barra dentro de la sesion (0 = primera barra del dia).
    bar_pos_in_session = sess.groupby(sess).cumcount() if hasattr(sess.groupby(sess), "cumcount") else None
    # pandas Series no tiene cumcount directo; se construye via groupby sobre un rango.
    pos_helper = pd.Series(np.arange(len(df)), index=df.index)
    bar_pos = pos_helper.groupby(sess).rank(method="first").astype(int) - 1

    trend_gate = close > trend_ma

    entry_bar_range = high - low

    out = pd.DataFrame(
        {
            "close": close,
            "trend_ma": trend_ma,
            "trend_gate": trend_gate.astype(float),
            "prev_session_close": prev_session_close,
            "session_open": session_open,
            "atr50": atr50,
            "gap_size": gap_size,
            "gap_threshold": gap_threshold,
            "had_gap_up": had_gap_up.astype(float),
            "running_session_low": running_session_low,
            "gap_unfilled": gap_unfilled.astype(float),
            "bar_pos_in_session": bar_pos,
            "entry_bar_range": entry_bar_range,
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_win, gap_min, stop_mult, hold_max):
    ind = indicators(df, trend_win, gap_min, stop_mult, hold_max)
    close = df["close"]
    high = df["high"]
    low = df["low"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    sess = _session_id(df.index)
    # Numero de la barra dentro de cada sesion (0-indexado) para identificar la
    # penultima barra (20:00 del broker) sin asumir un conteo fijo de barras/dia:
    # se detecta comparando con el total de barras que tendra esa sesion (ya conocido
    # solo retrospectivamente); en su lugar usamos la posicion absoluta dentro del
    # dia vía la hora del timestamp, que es informacion ya disponible en la barra actual.
    hours = pd.Series(df.index.hour, index=df.index)
    # Barra candidata a entrada: la de las 20:00 del broker (penultimo tramo),
    # excluyendo deliberadamente la de las 22:00 (ultimo tramo, tras el cierre del contado).
    is_2000_bar = hours == 20

    trend_gate = ind["trend_gate"] > 0.5
    had_gap_up = ind["had_gap_up"] > 0.5
    gap_unfilled = ind["gap_unfilled"] > 0.5

    valid = trend_gate & had_gap_up & gap_unfilled & is_2000_bar
    valid = valid & ind["trend_ma"].notna() & ind["atr50"].notna() & ind["prev_session_close"].notna()

    in_position = False
    entry_idx = None
    entry_price = None
    entry_range = None
    entered_session = None

    sess_vals = sess.values
    close_vals = close.values
    high_vals = high.values
    low_vals = low.values
    valid_vals = valid.values

    for i in range(n):
        if not in_position:
            if valid_vals[i]:
                # Como maximo una entrada por sesion: comprobamos que no se haya
                # entrado ya en esta misma sesion (redundante dado que estamos planos,
                # pero se deja explicito por el enunciado).
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                entry_range = high_vals[i] - low_vals[i]
                entered_session = sess_vals[i]
        else:
            bars_held = i - entry_idx
            stop_level = entry_price - stop_mult * entry_range
            hit_stop = close_vals[i] < stop_level
            bar_range_i = high_vals[i] - low_vals[i]
            hit_target = (bar_range_i > 3.0 * entry_range) and (close_vals[i] > entry_price)
            hit_time = bars_held >= hold_max

            if hit_stop or hit_target or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = None
                entry_price = None
                entry_range = None
                entered_session = None

    return entries, exits