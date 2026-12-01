import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_n": (10, 60, "int"),
    "rango_pct": (0.05, 0.6, "float"),
    "ma_n": (10, 60, "int"),
    "ma_buffer": (-0.03, 0.03, "float"),
}


def indicators(df, rango_n, rango_pct, ma_n, ma_buffer):
    day = df.index.normalize()

    # Rango de la sesion en curso, calculado solo con barras ya cerradas
    # (cummax/cummin dentro de cada dia: es no decreciente y en la ultima
    # barra de la sesion coincide exactamente con el rango completo del dia).
    grp = df.groupby(day)
    running_high = grp["high"].cummax()
    running_low = grp["low"].cummin()
    session_range = running_high - running_low

    # Series diarias (una fila por sesion) usadas solo para construir el
    # umbral de rango contraido y el filtro de tendencia.
    daily_range = df["high"].groupby(day).max() - df["low"].groupby(day).min()
    daily_close = df["close"].groupby(day).last()

    # shift(1) antes del rolling: el umbral y la media movil se calculan con
    # sesiones PREVIAS a la de hoy, para no filtrar informacion de la sesion
    # en curso a las barras intradia de la propia jornada.
    daily_range_threshold = (
        daily_range.shift(1).rolling(rango_n, min_periods=rango_n).quantile(rango_pct)
    )
    daily_ma = daily_close.shift(1).rolling(ma_n, min_periods=ma_n).mean()

    range_threshold = pd.Series(daily_range_threshold.reindex(day).to_numpy(), index=df.index)
    ma_prior = pd.Series(daily_ma.reindex(day).to_numpy(), index=df.index)

    # Barra que cierra la sesion de contado americana (~22:00 CET, estable
    # todo el ano porque el desfase horario EEUU-Europa se mantiene en 6h
    # salvo dias puntuales de cambio de horario).
    is_last_bar = pd.Series(df.index.hour == 22, index=df.index)

    # Primera barra de una sesion: cambia el dia respecto de la barra
    # anterior (solo usa el pasado, shift(1) hacia atras).
    day_series = pd.Series(day, index=df.index)
    is_first_bar = day_series != day_series.shift(1)

    out = pd.DataFrame(index=df.index)
    out["session_range"] = session_range
    out["range_threshold"] = range_threshold
    out["close"] = df["close"]
    out["ma_prior"] = ma_prior
    out["ma_upper"] = ma_prior * (1.0 + ma_buffer)
    out["is_last_bar"] = is_last_bar.astype(float)
    out["is_first_bar"] = is_first_bar.astype(float)
    return out


def generate_signals(df, rango_n, rango_pct, ma_n, ma_buffer):
    ind = indicators(df, rango_n, rango_pct, ma_n, ma_buffer)

    range_ok = ind["session_range"] < ind["range_threshold"]
    trend_ok = ind["close"] > ind["ma_upper"]
    valid = ind["range_threshold"].notna() & ind["ma_prior"].notna()

    entries = (ind["is_last_bar"] > 0) & range_ok & trend_ok & valid
    exits = ind["is_first_bar"] > 0

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits