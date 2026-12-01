import pandas as pd
import numpy as np

PARAM_SPACE = {
    "c": (2, 10, "int"),               # nº de barras horarias del viernes usadas para el retorno acumulado previo
    "ret_min": (0.0005, 0.03, "float"), # caída mínima exigida en esas c barras (valor positivo, se aplica en negativo)
    "g": (0.05, 2.0, "float"),          # hueco bajista mínimo del lunes, en múltiplos de ATR(atr_period)
    "s": (0.5, 4.0, "float"),           # stop, en múltiplos de ATR(atr_period), por debajo de la entrada
    "atr_period": (5, 40, "int"),       # periodo del ATR horario
}


def _session_key(df):
    # Un identificador de sesión por día de calendario (asume que el índice ya está en la zona horaria de la sesión)
    return pd.Series(df.index.date, index=df.index)


def indicators(df, c, ret_min, g, s, atr_period):
    high, low, close, open_ = df["high"], df["low"], df["close"], df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    # ATR conocido ANTES de la apertura de la barra actual (usa solo información hasta la barra previa)
    atr_signal = atr.shift(1)

    session_date = _session_key(df)

    # Cierre de cada sesión (agregado histórico, una fila por día ya completado)
    daily_close = close.groupby(session_date).last()
    prev_session_close = session_date.map(daily_close.shift(1))

    # Retorno acumulado en las últimas c barras de cada sesión (agregado histórico por día)
    def _last_c_return(x):
        if len(x) < c:
            return np.nan
        return x.iloc[-1] / x.iloc[-c] - 1.0

    daily_ret_c = close.groupby(session_date).apply(_last_c_return)
    prev_session_ret_c = session_date.map(daily_ret_c.shift(1))

    # Posición de la barra dentro de su sesión (1 = apertura) y tamaño total de la sesión
    bar_pos = df.groupby(session_date).cumcount() + 1
    bar_count = close.groupby(session_date).transform("size")
    is_session_end = (bar_pos == bar_count).astype(float)
    is_session_start = (bar_pos == 1)

    weekday = pd.Series(df.index.weekday, index=df.index)
    is_monday = weekday == 0

    gap = open_ - prev_session_close
    gap_atr_units = gap / atr_signal

    entry_ok = (
        is_monday
        & is_session_start
        & prev_session_ret_c.notna()
        & (prev_session_ret_c <= -ret_min)
        & atr_signal.notna()
        & (gap <= -g * atr_signal)
    )

    entry_price_raw = open_.where(entry_ok)
    entry_atr_raw = atr_signal.where(entry_ok)

    entry_price = entry_price_raw.groupby(session_date).transform(lambda s: s.ffill())
    entry_atr = entry_atr_raw.groupby(session_date).transform(lambda s: s.ffill())

    stop_level = entry_price - s * entry_atr
    dist_to_gap_close = close - entry_price  # >=0 cuando se ha cerrado el hueco

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["gap"] = gap
    out["gap_atr_units"] = gap_atr_units
    out["prev_session_ret_c"] = prev_session_ret_c
    out["bar_pos"] = bar_pos.astype(float)
    out["is_session_end"] = is_session_end
    out["entry_price"] = entry_price
    out["entry_atr"] = entry_atr
    out["stop_level"] = stop_level
    out["dist_to_gap_close"] = dist_to_gap_close

    return out


def generate_signals(df, c, ret_min, g, s, atr_period):
    ind = indicators(df, c, ret_min, g, s, atr_period)

    session_date = _session_key(df)
    weekday = pd.Series(df.index.weekday, index=df.index)
    is_monday = weekday == 0
    is_session_start = ind["bar_pos"] == 1

    high, low, close, open_ = df["high"], df["low"], df["close"], df["open"]

    atr_signal = ind["atr"].shift(1)
    prev_session_close = session_date.map(close.groupby(session_date).last().shift(1))
    gap = open_ - prev_session_close

    entries = (
        is_monday
        & is_session_start
        & ind["prev_session_ret_c"].notna()
        & (ind["prev_session_ret_c"] <= -ret_min)
        & atr_signal.notna()
        & (gap <= -g * atr_signal)
    )
    entries = entries.fillna(False).astype(bool)

    has_position = ind["entry_price"].notna()
    not_entry_bar = ind["bar_pos"] > 1

    gap_closed = has_position & (close >= ind["entry_price"])
    stop_hit = has_position & ind["entry_atr"].notna() & (low <= ind["stop_level"])
    session_end = has_position & (ind["is_session_end"] == 1.0)

    exits = (gap_closed | stop_hit | session_end) & not_entry_bar
    exits = exits.fillna(False).astype(bool)

    return entries, exits