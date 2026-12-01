import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_entrada": (17, 23, "int"),
    "hora_salida": (10, 16, "int"),
    "k_skip": (1.2, 4.0, "float"),
    "n_sesiones": (5, 40, "int"),
}


def _session_running_range(df, hora_salida, hora_entrada):
    """Rango acumulado (high-low) de la sesion diurna en curso, calculado
    solo con barras ya cerradas: crece de forma causal a lo largo del dia
    y no usa nunca informacion de barras futuras."""
    hours = df.index.hour
    dates = df.index.normalize()
    session_mask = (hours >= hora_salida) & (hours < hora_entrada)

    high_masked = df["high"].where(session_mask)
    low_masked = df["low"].where(session_mask)

    running_high = high_masked.groupby(dates).cummax()
    running_high = running_high.groupby(dates).ffill()

    running_low = low_masked.groupby(dates).cummin()
    running_low = running_low.groupby(dates).ffill()

    return running_high - running_low


def _entry_filter_series(df, hora_entrada, hora_salida, n_sesiones):
    """Devuelve dos series alineadas con df, con valores solo en la barra
    de entrada de cada dia: el rango de la sesion diurna que acaba de
    terminar y la media de ese mismo rango en los n_sesiones dias
    anteriores (excluyendo el dia en curso, por eso el shift(1))."""
    running_range = _session_running_range(df, hora_salida, hora_entrada)
    entry_hour_mask = df.index.hour == hora_entrada

    session_range_at_entry = running_range.where(entry_hour_mask)

    daily = session_range_at_entry.dropna()
    daily.index = daily.index.normalize()

    avg_daily = daily.rolling(n_sesiones, min_periods=n_sesiones).mean().shift(1)

    avg_range = pd.Series(np.nan, index=df.index)
    entry_positions = df.index[entry_hour_mask]
    avg_range.loc[entry_positions] = avg_daily.reindex(entry_positions.normalize()).values

    return session_range_at_entry, avg_range


def indicators(df, hora_entrada, hora_salida, k_skip, n_sesiones):
    running_range = _session_running_range(df, hora_salida, hora_entrada)
    session_range_at_entry, avg_range = _entry_filter_series(
        df, hora_entrada, hora_salida, n_sesiones
    )

    avg_range_filled = avg_range.ffill()
    session_range_filled = session_range_at_entry.ffill()
    ratio = session_range_filled / avg_range_filled

    out = pd.DataFrame(index=df.index)
    out["session_range_running"] = running_range
    out["session_range_at_entry"] = session_range_filled
    out["avg_range_baseline"] = avg_range_filled
    out["range_ratio"] = ratio
    out["k_skip_threshold"] = k_skip * avg_range_filled
    return out


def generate_signals(df, hora_entrada, hora_salida, k_skip, n_sesiones):
    hours = df.index.hour
    entry_hour_mask = hours == hora_entrada
    exit_hour_mask = hours == hora_salida

    session_range_at_entry, avg_range = _entry_filter_series(
        df, hora_entrada, hora_salida, n_sesiones
    )

    filtro_ok = session_range_at_entry <= (k_skip * avg_range)
    filtro_ok = filtro_ok.fillna(False)

    entries = pd.Series(entry_hour_mask, index=df.index) & filtro_ok
    exits = pd.Series(exit_hour_mask, index=df.index)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits