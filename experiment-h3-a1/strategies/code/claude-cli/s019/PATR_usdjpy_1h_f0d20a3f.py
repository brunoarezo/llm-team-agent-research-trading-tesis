import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ent": (21, 25, "int"),
    "hold_bars": (2, 8, "int"),
    "mult_rango": (0.3, 1.2, "float"),
    "n_med": (5, 30, "int"),
}


def _session_context(df, n_med):
    # Sesion = dia UTC (agregando velas horarias por fecha normalizada).
    day = df.index.normalize()

    daily_high = df["high"].groupby(day).max()
    daily_low = df["low"].groupby(day).min()
    sess_range = (daily_high - daily_low).sort_index()

    # Mediana de rango de las n_med sesiones que terminan en cada sesion
    # (incluida esa misma sesion como la mas reciente del conjunto).
    med_range_incl = sess_range.rolling(window=n_med, min_periods=n_med).median()

    # Para la sesion en curso, la referencia valida es la sesion cerrada
    # anterior (una posicion atras en la serie diaria) y la mediana de las
    # n_med sesiones que terminan en esa sesion anterior (tambien atras
    # una posicion). Todo queda fijado antes de que empiece la sesion actual.
    prev_range_daily = sess_range.shift(1)
    prev_med_daily = med_range_incl.shift(1)

    prev_range = pd.Series(prev_range_daily.reindex(day).to_numpy(), index=df.index)
    prev_med = pd.Series(prev_med_daily.reindex(day).to_numpy(), index=df.index)
    return prev_range, prev_med


def indicators(df, hora_ent, hold_bars, mult_rango, n_med):
    prev_range, prev_med = _session_context(df, n_med)
    ratio = prev_range / prev_med

    out = pd.DataFrame(index=df.index)
    out["hour_utc"] = df.index.hour.astype(float)
    out["prev_sess_range"] = prev_range
    out["med_sess_range"] = prev_med
    out["range_ratio"] = ratio
    return out


def generate_signals(df, hora_ent, hold_bars, mult_rango, n_med):
    ind = indicators(df, hora_ent, hold_bars, mult_rango, n_med)

    target_hour = hora_ent % 24
    is_entry_hour = pd.Series(df.index.hour == target_hour, index=df.index)

    # Sesion previa (ya cerrada) sin rango extremo: por debajo de
    # mult_rango veces la mediana de rango de las ultimas n_med sesiones.
    # Comparaciones con NaN (arranque de la serie) resultan False, asi
    # que no se opera hasta tener historia suficiente.
    calm_prior_session = ind["range_ratio"] < mult_rango

    entries = (is_entry_hour & calm_prior_session).fillna(False)

    exits = entries.shift(hold_bars, fill_value=False)

    return entries, exits