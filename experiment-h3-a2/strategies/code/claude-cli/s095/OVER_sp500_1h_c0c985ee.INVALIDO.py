import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "range_mult": (0.4, 2.2, "float"),
    "range_win": (5, 50, "int"),
}

_OPEN_HOUR = 9
_CLOSE_HOUR = 15


def _session_frame(df, range_mult, range_win):
    idx = df.index
    hour = idx.hour
    session_date = idx.normalize()

    is_open_bar = pd.Series(hour == _OPEN_HOUR, index=idx)
    is_close_bar = pd.Series(hour == _CLOSE_HOUR, index=idx)

    session_key = pd.Series(session_date, index=idx)

    # Rango acumulado dentro de la sesion en curso (causal: solo usa barras
    # ya impresas de la propia jornada, hasta la barra actual).
    day_high = df["high"].groupby(session_key).cummax()
    day_low = df["low"].groupby(session_key).cummin()
    day_range = day_high - day_low

    # Un valor de rango por sesion completada, tomado en su propia barra de cierre.
    close_ranges = day_range[is_close_bar]
    close_dates = session_key[is_close_bar]
    daily_range = pd.Series(close_ranges.values, index=close_dates.values)

    # Media movil sobre las ultimas range_win sesiones YA CERRADAS.
    # shift(1) aqui es un desplazamiento posicional entero (no de fecha/freq),
    # por eso no requiere ni depende de una frecuencia definida en el indice.
    daily_avg_range = (
        daily_range.rolling(window=range_win, min_periods=range_win).mean().shift(1)
    )
    avg_range_by_date = daily_avg_range.groupby(daily_avg_range.index).last()

    avg_range = session_key.map(avg_range_by_date)
    avg_range.index = idx

    return day_range, avg_range, is_open_bar, is_close_bar


def indicators(df, range_mult, range_win):
    day_range, avg_range, is_open_bar, is_close_bar = _session_frame(
        df, range_mult, range_win
    )

    out = pd.DataFrame(index=df.index)
    out["session_range"] = day_range
    out["avg_session_range"] = avg_range
    out["range_threshold"] = range_mult * avg_range
    out["range_ratio"] = day_range / avg_range
    out["is_session_open_bar"] = is_open_bar.astype(float)
    out["is_session_close_bar"] = is_close_bar.astype(float)
    return out


def generate_signals(df, range_mult, range_win):
    day_range, avg_range, is_open_bar, is_close_bar = _session_frame(
        df, range_mult, range_win
    )

    valid = avg_range.notna() & day_range.notna()
    contained = day_range < (range_mult * avg_range)

    entries = (is_close_bar & valid & contained).reindex(df.index, fill_value=False)
    exits = is_open_bar.reindex(df.index, fill_value=False)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits