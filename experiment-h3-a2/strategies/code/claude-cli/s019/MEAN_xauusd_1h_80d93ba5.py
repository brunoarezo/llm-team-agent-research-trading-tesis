import pandas as pd
import numpy as np

# --- Constantes estructurales de la idea (no son parámetros libres) ---
# Se asume índice datetime en UTC. Apertura de Londres/Europa ~07:00 UTC,
# apertura de Nueva York ~13:00 UTC.
EUROPE_OPEN_HOUR = 7
NY_OPEN_HOUR = 13

PARAM_SPACE = {
    "umbral_pct": (5.0, 40.0, "float"),
    "n_dias": (20, 120, "int"),
    "hold_bars": (1, 8, "int"),
    "horas_sesion_ny": (4, 10, "int"),
}


def _eu_session_daily_returns(df):
    """Retorno de la sesión europea (open europeo -> close última barra
    antes de NY) por día, usando solo información ya cerrada."""
    hour = df.index.hour
    dates = df.index.normalize()

    is_eu_open = hour == EUROPE_OPEN_HOUR
    is_eu_close = hour == (NY_OPEN_HOUR - 1) % 24

    eu_open_daily = pd.Series(
        df.loc[is_eu_open, "open"].values, index=dates[is_eu_open]
    )
    eu_close_daily = pd.Series(
        df.loc[is_eu_close, "close"].values, index=dates[is_eu_close]
    )

    eu_return_daily = (eu_close_daily / eu_open_daily - 1.0).dropna()
    eu_return_daily = eu_return_daily[~eu_return_daily.index.duplicated()]
    return eu_return_daily.sort_index()


def indicators(df, umbral_pct, n_dias, hold_bars, horas_sesion_ny):
    hour = df.index.hour
    dates = df.index.normalize()
    is_ny_open = hour == NY_OPEN_HOUR

    eu_return_daily = _eu_session_daily_returns(df)

    # Umbral = percentil umbral_pct de los últimos n_dias días COMPLETOS
    # anteriores (shift(1) antes del rolling evita usar el retorno del día
    # en curso para construir su propio umbral).
    threshold_daily = (
        eu_return_daily.shift(1)
        .rolling(n_dias, min_periods=n_dias)
        .quantile(umbral_pct / 100.0)
    )

    eu_return_col = pd.Series(np.nan, index=df.index)
    threshold_col = pd.Series(np.nan, index=df.index)

    ny_open_dates = dates[is_ny_open]
    eu_return_col.loc[is_ny_open] = eu_return_daily.reindex(ny_open_dates).values
    threshold_col.loc[is_ny_open] = threshold_daily.reindex(ny_open_dates).values

    return pd.DataFrame(
        {
            "eu_session_return": eu_return_col,
            "entry_threshold": threshold_col,
        },
        index=df.index,
    )


def generate_signals(df, umbral_pct, n_dias, hold_bars, horas_sesion_ny):
    ind = indicators(df, umbral_pct, n_dias, hold_bars, horas_sesion_ny)

    entries = pd.Series(False, index=df.index)
    valid = ind["eu_session_return"].notna() & ind["entry_threshold"].notna()
    entries.loc[valid] = (
        ind.loc[valid, "eu_session_return"] < ind.loc[valid, "entry_threshold"]
    )

    exits = pd.Series(False, index=df.index)

    n = len(df)
    hour_arr = df.index.hour.values
    date_arr = df.index.normalize().values

    ny_close_hour = NY_OPEN_HOUR + horas_sesion_ny  # hora UTC de cierre de NY

    entry_positions = np.flatnonzero(entries.values)
    for pos in entry_positions:
        entry_date = date_arr[pos]
        day_positions = np.flatnonzero(date_arr == entry_date)

        close_candidates = day_positions[hour_arr[day_positions] <= ny_close_hour]
        if close_candidates.size > 0:
            close_pos = close_candidates.max()
        else:
            close_pos = day_positions.max()

        exit_pos = min(pos + hold_bars, close_pos, n - 1)
        exits.iloc[exit_pos] = True

    return entries, exits