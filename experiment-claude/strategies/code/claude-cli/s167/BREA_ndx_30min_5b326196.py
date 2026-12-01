import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "min_bars": (3, 15, "int"),        # barras previas mínimas de sesión para validar el máximo
    "range_mult": (1.0, 3.0, "float"),  # múltiplo de expansión de rango exigido
    "trend_n": (10, 60, "int"),         # ventana de la media móvil de tendencia
    "atr_mult": (1.5, 5.0, "float"),    # múltiplo de ATR para el trailing stop
    "avg_range_n": (10, 40, "int"),     # ventana para el rango medio reciente
}


def _session_date(df):
    return pd.Series(df.index.date, index=df.index)


def indicators(df, min_bars, range_mult, trend_n, atr_mult, avg_range_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    session_date = _session_date(df)

    # --- Rango de cada barra y su media reciente (excluyendo la barra actual) ---
    bar_range = high - low
    avg_range = bar_range.rolling(avg_range_n, min_periods=avg_range_n).mean().shift(1)

    # --- Máximo acumulado de la sesión, calculado SOLO con barras previas ya cerradas ---
    # shift(1) dentro de cada sesión: valor de la barra anterior (o NaN si es la primera).
    prev_high_in_session = high.groupby(session_date).shift(1)
    # cummax dentro de la sesión de esos valores ya desplazados -> máximo de todas las
    # barras estrictamente previas, nunca incluye la barra actual ni futuras.
    prior_session_high = prev_high_in_session.groupby(session_date).cummax()

    # --- Nº de barras previas ya cerradas en la sesión (0 en la primera barra del día) ---
    bars_in_session = session_date.groupby(session_date).cumcount()
    bars_in_session = pd.Series(bars_in_session.values, index=df.index)

    # --- Media móvil de tendencia (usa únicamente cierres hasta la barra actual) ---
    trend_ma = close.rolling(trend_n, min_periods=trend_n).mean()

    # --- ATR(14) causal (usa el cierre previo, shift positivo = pasado) ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    # --- Detección causal de "última barra de sesión" ---
    # No usamos el máximo de tiempo-de-día de LA MISMA sesión (eso exigiría conocer
    # de antemano la barra final del día -> información futura). En su lugar usamos
    # el time-of-day máximo observado en la sesión ANTERIOR YA COMPLETADA como
    # referencia de "hora de cierre esperada" para la sesión actual. Esto solo usa
    # información de sesiones pasadas, nunca de la sesión en curso ni del futuro.
    tod = pd.Series(df.index.hour * 60 + df.index.minute, index=df.index)
    day_max_tod = tod.groupby(session_date).max()  # tabla resumen por día (histórica)
    day_max_tod_prev = day_max_tod.shift(1)  # día anterior completo (shift positivo = pasado)
    expected_close_tod = session_date.map(day_max_tod_prev)
    expected_close_tod = pd.Series(expected_close_tod.values, index=df.index)
    is_last_bar_session = (tod >= expected_close_tod) & expected_close_tod.notna()

    entry_condition = (
        (bars_in_session >= min_bars)
        & (close > prior_session_high)
        & (bar_range > range_mult * avg_range)
        & (close > trend_ma)
    ).fillna(False)

    out = pd.DataFrame(
        {
            "bar_range": bar_range,
            "avg_range": avg_range,
            "prior_session_high": prior_session_high,
            "bars_in_session": bars_in_session,
            "trend_ma": trend_ma,
            "atr": atr,
            "expected_close_tod": expected_close_tod,
            "is_last_bar_session": is_last_bar_session.astype(bool),
            "entry_condition": entry_condition.astype(bool),
        },
        index=df.index,
    )
    return out


def generate_signals(df, min_bars, range_mult, trend_n, atr_mult, avg_range_n):
    ind = indicators(df, min_bars, range_mult, trend_n, atr_mult, avg_range_n)

    # La señal calculada en la barra t (ya cerrada) dispara la entrada en la
    # apertura de la barra t+1 -> desplazamos hacia adelante (shift positivo,
    # pasado -> presente, NUNCA shift(-n)).
    signal_pending = ind["entry_condition"].shift(1).fillna(False).to_numpy()

    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    last_bar_vals = ind["is_last_bar_session"].to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    highest_since_entry = -np.inf

    for i in range(n):
        if not in_position:
            if signal_pending[i]:
                entries_arr[i] = True
                in_position = True
                highest_since_entry = high[i]
        else:
            if high[i] > highest_since_entry:
                highest_since_entry = high[i]

            atr_i = atr_vals[i]
            if np.isnan(atr_i):
                hit_stop = False
            else:
                stop_level = highest_since_entry - atr_mult * atr_i
                hit_stop = low[i] <= stop_level

            forced_close = bool(last_bar_vals[i])

            if hit_stop or forced_close:
                exits_arr[i] = True
                in_position = False
                highest_since_entry = -np.inf

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits