import pandas as pd
import numpy as np

PARAM_SPACE = {
    "max_rango": (0.5, 1.5, "float"),
    "n_rango": (5, 60, "int"),
    "banda_cierre": (0.2, 0.95, "float"),
}


def _session_building_blocks(df, n_rango):
    """Calcula, de forma causal (sin mirar al futuro), los bloques de
    construcción por sesión: rango acumulado del día en curso, rango medio
    de los `n_rango` días PREVIOS (excluyendo el día actual) y flags de
    primera/última barra de cada sesión."""
    date_key = df.index.date

    grp = df.groupby(date_key)

    # Máximo/mínimo acumulado dentro del día: en cualquier barra solo usa
    # información de esa misma barra y las anteriores del mismo día.
    day_high_so_far = grp["high"].cummax()
    day_low_so_far = grp["low"].cummin()

    # Posición de la barra dentro de la sesión (sin usar shift(-n), solo
    # metadatos de calendario/horario, no precios futuros).
    bar_from_start = grp.cumcount()
    bar_from_end = grp.cumcount(ascending=False)
    is_first_bar = bar_from_start == 0
    is_last_bar = bar_from_end == 0

    # Rango diario completo por sesión (agregado), usado SOLO para construir
    # la media de sesiones PASADAS (shift(1) sobre la serie diaria evita
    # usar el propio día en su media).
    daily_full = df.groupby(date_key).agg(d_high=("high", "max"), d_low=("low", "min"))
    daily_full["d_range"] = daily_full["d_high"] - daily_full["d_low"]
    daily_full["avg_range_prior"] = (
        daily_full["d_range"].rolling(n_rango).mean().shift(1)
    )

    date_series = pd.Series(date_key, index=df.index)
    avg_range_prior = date_series.map(daily_full["avg_range_prior"])

    day_range_so_far = day_high_so_far - day_low_so_far

    return {
        "day_high_so_far": day_high_so_far,
        "day_low_so_far": day_low_so_far,
        "day_range_so_far": day_range_so_far,
        "avg_range_prior": avg_range_prior,
        "is_first_bar": is_first_bar,
        "is_last_bar": is_last_bar,
    }


def indicators(df, max_rango, n_rango, banda_cierre):
    blocks = _session_building_blocks(df, n_rango)

    day_high_so_far = blocks["day_high_so_far"]
    day_low_so_far = blocks["day_low_so_far"]
    day_range_so_far = blocks["day_range_so_far"]
    avg_range_prior = blocks["avg_range_prior"]

    band_low = day_low_so_far + (1 - banda_cierre) / 2.0 * day_range_so_far
    band_high = day_low_so_far + (1 + banda_cierre) / 2.0 * day_range_so_far

    rango_ratio = day_range_so_far / avg_range_prior
    umbral_max_rango = pd.Series(max_rango, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["day_range_so_far"] = day_range_so_far
    out["avg_range_prior"] = avg_range_prior
    out["rango_ratio"] = rango_ratio
    out["umbral_max_rango"] = umbral_max_rango
    out["band_low"] = band_low
    out["band_high"] = band_high
    out["close"] = df["close"]
    out["is_first_bar"] = blocks["is_first_bar"].astype(float)
    out["is_last_bar"] = blocks["is_last_bar"].astype(float)

    return out


def generate_signals(df, max_rango, n_rango, banda_cierre):
    ind = indicators(df, max_rango=max_rango, n_rango=n_rango, banda_cierre=banda_cierre)

    is_last_bar = ind["is_last_bar"].astype(bool)
    is_first_bar = ind["is_first_bar"].astype(bool)

    range_ok = ind["day_range_so_far"] <= (max_rango * ind["avg_range_prior"])
    close_in_band = (ind["close"] >= ind["band_low"]) & (ind["close"] <= ind["band_high"])

    range_ok = range_ok.fillna(False)
    close_in_band = close_in_band.fillna(False)

    entries = is_last_bar & range_ok & close_in_band
    exits = is_first_bar

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits