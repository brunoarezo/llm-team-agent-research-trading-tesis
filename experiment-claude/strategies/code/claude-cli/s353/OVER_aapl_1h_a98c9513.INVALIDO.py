import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_rango": (0.5, 2.5, "float"),
    "n_sesiones": (5, 40, "int"),
}


def _session_frame(df, k_rango, n_sesiones):
    """Construye, por sesión (fecha), el rango de la sesión y el rango medio
    de las n_sesiones sesiones anteriores, y los mapea a cada barra."""
    dates = pd.Series(df.index.normalize(), index=df.index)

    # Primera / última barra de cada sesion, usando solo la marca temporal
    # (conocida de antemano por el calendario de mercado, no datos de precio
    # futuros): comparamos el timestamp de cada barra contra el min/max de
    # timestamps de su propia sesion.
    idx_series = pd.Series(df.index, index=df.index)
    first_ts = idx_series.groupby(dates).transform("min")
    last_ts = idx_series.groupby(dates).transform("max")
    is_first_bar = idx_series == first_ts
    is_last_bar = idx_series == last_ts

    # Rango de cada sesion completa (high-low intradiario), uno por fecha.
    range_by_date = df.groupby(dates).apply(lambda g: g["high"].max() - g["low"].min())
    range_by_date = range_by_date.sort_index()

    # Para la sesion que termina en la barra de entrada (sesion N), la
    # "sesion anterior ya cerrada" es N-1, y el promedio se calcula con las
    # n_sesiones sesiones previas a esa N-1 (todo estrictamente pasado).
    prev_session_range = range_by_date.shift(1)
    avg_prior_range = prev_session_range.shift(1).rolling(
        window=int(n_sesiones), min_periods=int(n_sesiones)
    ).mean()

    contained = prev_session_range < (k_rango * avg_prior_range)

    # Mapeo de la tabla por fecha a cada barra.
    prev_session_range_bar = dates.map(prev_session_range)
    avg_prior_range_bar = dates.map(avg_prior_range)
    contained_bar = dates.map(contained).fillna(False).astype(bool)

    out = pd.DataFrame(index=df.index)
    out["is_first_bar"] = is_first_bar.astype(int)
    out["is_last_bar"] = is_last_bar.astype(int)
    out["prev_session_range"] = prev_session_range_bar
    out["avg_prior_range"] = avg_prior_range_bar
    out["rango_ratio"] = prev_session_range_bar / avg_prior_range_bar
    out["sesion_contenida"] = contained_bar.astype(int)
    return out


def indicators(df, k_rango, n_sesiones):
    info = _session_frame(df, k_rango, n_sesiones)
    return info[["is_first_bar", "is_last_bar", "prev_session_range",
                 "avg_prior_range", "rango_ratio", "sesion_contenida"]]


def generate_signals(df, k_rango, n_sesiones):
    info = _session_frame(df, k_rango, n_sesiones)

    is_last_bar = info["is_last_bar"].astype(bool)
    sesion_contenida = info["sesion_contenida"].astype(bool)

    # Entrada: cierre de la ultima barra de la sesion, solo si la sesion
    # anterior (ya cerrada) tuvo rango contenido frente a su historia previa.
    entries = is_last_bar & sesion_contenida

    # Salida: cierre de la primera barra de la sesion siguiente, es decir,
    # la barra inmediatamente posterior a una entrada (se mira hacia atras,
    # no hacia adelante: en la barra t solo preguntamos si en t-1 hubo
    # entrada).
    exits = entries.shift(1).fillna(False).astype(bool)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits