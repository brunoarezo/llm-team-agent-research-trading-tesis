import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (2, 8, "int"),
    "impulso_pct": (0.0005, 0.01, "float"),
    "frac_rango": (0.3, 2.0, "float"),
}


def _session_building_blocks(df):
    """Bloques causales por sesión: nunca usan barras futuras."""
    dates = pd.Series(df.index.date, index=df.index)

    bar_idx = dates.groupby(dates).cumcount()
    session_size = dates.groupby(dates).transform("size")

    first_open = df["open"].groupby(dates).transform("first")
    first_close = df["close"].groupby(dates).transform("first")
    first_high = df["high"].groupby(dates).transform("first")
    first_low = df["low"].groupby(dates).transform("first")
    first_range = first_high - first_low

    bar_range = df["high"] - df["low"]
    session_cumsum = bar_range.groupby(dates).cumsum()
    cum_before_current = session_cumsum - bar_range
    # suma de rangos de las barras intermedias (índice 1 .. bar_idx-1)
    middle_cum_range = (cum_before_current - first_range).clip(lower=0)

    impulso = (first_close - first_open) / first_open

    return bar_idx, session_size, impulso, first_range, middle_cum_range


def indicators(df, hora_entrada, impulso_pct, frac_rango):
    bar_idx, session_size, impulso, first_range, middle_cum_range = _session_building_blocks(df)

    out = pd.DataFrame(index=df.index)
    out["bar_idx"] = bar_idx
    out["session_size"] = session_size
    out["impulso_apertura"] = impulso
    out["rango_primera_barra"] = first_range
    out["rango_acumulado_medio"] = middle_cum_range
    out["umbral_rango"] = frac_rango * first_range
    out["es_barra_entrada"] = (bar_idx == hora_entrada).astype(int)
    return out


def generate_signals(df, hora_entrada, impulso_pct, frac_rango):
    bar_idx, session_size, impulso, first_range, middle_cum_range = _session_building_blocks(df)

    es_barra_entrada = bar_idx == hora_entrada
    impulso_valido = impulso > impulso_pct
    rango_valido = first_range > 0
    consolidacion = middle_cum_range < (frac_rango * first_range)

    entries = (es_barra_entrada & impulso_valido & rango_valido & consolidacion).fillna(False)

    es_ultima_barra = bar_idx == (session_size - 1)
    exits = es_ultima_barra.fillna(False)

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits