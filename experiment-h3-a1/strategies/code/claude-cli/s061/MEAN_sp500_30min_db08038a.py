import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_open": (1, 6, "int"),
    "k": (0.5, 3.0, "float"),
    "atr_period": (5, 30, "int"),
    "hold_max": (2, 20, "int"),
}

# Definición estructural de la sesión americana (hora local del feed).
# Es un dato fijo del calendario de mercado, no un parámetro optimizable:
# no depende de ninguna barra futura, solo de la marca de tiempo propia
# de cada barra.
_SESSION_START = (9, 30)      # apertura de la sesión americana
_SESSION_LAST_BAR = (15, 30)  # última barra de 30min de la sesión (cubre 15:30-16:00)


def _session_flags(df):
    """Flags calculados únicamente a partir de la marca de tiempo de la propia
    barra (hour/minute del índice). No usan ninguna barra futura."""
    hours = df.index.hour
    minutes = df.index.minute
    start_h, start_m = _SESSION_START
    end_h, end_m = _SESSION_LAST_BAR

    start_ok = (hours > start_h) | ((hours == start_h) & (minutes >= start_m))
    end_ok = (hours < end_h) | ((hours == end_h) & (minutes <= end_m))

    is_us_session = pd.Series(start_ok & end_ok, index=df.index)
    # fin de sesión = la propia barra es la última barra de 30min de la sesión
    # (comparación contra su propia hora, no contra la barra siguiente)
    is_session_end = pd.Series((hours == end_h) & (minutes == end_m), index=df.index)
    session_date = pd.Series(df.index.normalize(), index=df.index)
    return is_us_session, is_session_end, session_date


def _atr(df, atr_period):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=atr_period, min_periods=atr_period).mean()


def indicators(df, n_open, k, atr_period, hold_max):
    is_us_session, is_session_end, session_date = _session_flags(df)

    atr = _atr(df, atr_period)

    # Cierre de la sesión anterior: se agrega sobre una sesión YA COMPLETADA
    # (fecha estrictamente anterior a la de la barra actual) y se desplaza un
    # día de sesión completo. Nunca usa barras de la sesión en curso.
    session_close = df["close"].where(is_us_session).groupby(session_date).last()
    prev_session_close_by_date = session_close.shift(1)
    prev_session_close = session_date.map(prev_session_close_by_date)

    # Posición de la barra dentro de su propia sesión (1, 2, 3, ...):
    # se calcula con cumcount SOLO sobre las barras de sesión ya vistas
    # (presentes y pasadas), nunca con barras futuras.
    sess_only_dates = session_date[is_us_session]
    pos_values = sess_only_dates.groupby(sess_only_dates).cumcount() + 1
    bar_pos = pd.Series(np.nan, index=df.index)
    bar_pos.loc[is_us_session] = pos_values.values

    gap = df["close"] - prev_session_close
    threshold = k * atr

    out = pd.DataFrame(
        {
            "atr": atr,
            "prev_session_close": prev_session_close,
            "gap": gap,
            "threshold": threshold,
            "bar_pos": bar_pos,
            "is_us_session": is_us_session.astype(float),
            "is_session_end": is_session_end.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_open, k, atr_period, hold_max):
    ind = indicators(df, n_open=n_open, k=k, atr_period=atr_period, hold_max=hold_max)

    is_us_session = ind["is_us_session"] > 0.5
    is_session_end = ind["is_session_end"] > 0.5
    bar_pos = ind["bar_pos"]
    prev_close = ind["prev_session_close"]
    atr = ind["atr"]
    close = df["close"]

    valid = is_us_session & (bar_pos <= n_open) & prev_close.notna() & atr.notna()
    raw_signal = (valid & (close < (prev_close - k * atr))).to_numpy()

    close_arr = close.to_numpy()
    prev_close_arr = prev_close.to_numpy()
    is_session_end_arr = is_session_end.to_numpy()

    n = len(df)
    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0
    entry_prev_close = np.nan

    # Recorrido secuencial: en cada paso i solo se usa información de la
    # barra i o anteriores (estado acumulado), nunca de barras futuras.
    for i in range(n):
        if in_position:
            bars_since_entry += 1
            cond_gap_closed = close_arr[i] > entry_prev_close
            cond_hold_max = bars_since_entry >= hold_max
            cond_session_end = bool(is_session_end_arr[i])
            if cond_gap_closed or cond_hold_max or cond_session_end:
                exits_out[i] = True
                in_position = False

        if (not in_position) and raw_signal[i]:
            entries_out[i] = True
            in_position = True
            bars_since_entry = 0
            entry_prev_close = prev_close_arr[i]

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)
    return entries, exits