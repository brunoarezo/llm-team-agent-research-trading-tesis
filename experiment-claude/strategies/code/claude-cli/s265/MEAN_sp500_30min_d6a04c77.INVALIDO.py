import numpy as np
import pandas as pd

PARAM_SPACE = {
    "gap_min": (0.001, 0.02, "float"),
    "hold_max": (3, 40, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "atr_period": (10, 30, "int"),
}


def _day_key(df):
    # Etiqueta de día de negociación (fecha sin hora), como Serie normal
    # (no como DatetimeIndex) para poder usar shift() posicional sin
    # depender de una frecuencia fija del índice (evita NullFrequencyError
    # con datos intradía irregulares, fines de semana, festivos, etc.).
    return pd.Series(df.index.normalize(), index=df.index)


def indicators(df, gap_min, hold_max, stop_atr, atr_period):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    day = _day_key(df)

    # Primera barra de cada día de negociación.
    is_first_bar = day.ne(day.shift(1))

    # Open y low de la primera barra del día, propagados (hacia adelante,
    # nunca hacia atrás) a todas las barras del mismo día: son datos ya
    # conocidos desde que ocurrió la primera barra.
    day_open_first = open_.groupby(day).transform("first")
    day_low_first = low.groupby(day).transform("first")

    # Cierre de la última barra de cada día anterior, alineado con la
    # fecha del día actual: shift() aquí es posicional sobre una Serie
    # normal (no sobre un DatetimeIndex), por lo que no requiere freq.
    daily_last_close = close.groupby(day).last()
    prev_day_close = daily_last_close.shift(1)
    prev_close = day.map(prev_day_close)

    gap = (day_open_first - prev_close) / prev_close

    prev_close_bar = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close_bar).abs(),
            (low - prev_close_bar).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    stop_level = day_low_first - stop_atr * atr

    out = pd.DataFrame(index=df.index)
    out["is_first_bar"] = is_first_bar.astype(float)
    out["gap"] = gap
    out["day_open_first"] = day_open_first
    out["day_low_first"] = day_low_first
    out["prev_close"] = prev_close
    out["atr"] = atr
    out["stop_level"] = stop_level
    out["hold_max"] = float(hold_max)
    return out


def generate_signals(df, gap_min, hold_max, stop_atr, atr_period):
    ind = indicators(df, gap_min, hold_max, stop_atr, atr_period)

    close = df["close"]
    low = df["low"]

    day = _day_key(df)
    is_first_bar = day.ne(day.shift(1))
    # Segunda barra del día: la que sigue inmediatamente a la primera,
    # excluyendo el caso patológico de un día con una sola barra.
    is_second_bar = is_first_bar.shift(1).fillna(False).astype(bool) & (~is_first_bar)

    gap_condition = ind["gap"] < -gap_min
    low_first = ind["day_low_first"]

    no_new_low = low >= low_first
    closes_above_low = close > low_first

    entries = (is_second_bar & gap_condition & no_new_low & closes_above_low).fillna(False)
    entries = entries.astype(bool)

    # Barras transcurridas desde la última entrada (shift/ffill posicionales,
    # solo usan información pasada).
    idx_pos = np.arange(len(df))
    entry_marker = pd.Series(np.where(entries.values, idx_pos, np.nan), index=df.index)
    last_entry_idx = entry_marker.ffill()
    has_entry = last_entry_idx.notna()
    bars_since_entry = pd.Series(idx_pos, index=df.index) - last_entry_idx

    gap_closed = close >= ind["prev_close"]
    stop_hit = close < ind["stop_level"]
    hold_done = bars_since_entry >= hold_max

    valid = has_entry & (bars_since_entry >= 1)
    exits = ((gap_closed | stop_hit | hold_done) & valid).fillna(False)
    exits = exits.astype(bool)

    return entries, exits