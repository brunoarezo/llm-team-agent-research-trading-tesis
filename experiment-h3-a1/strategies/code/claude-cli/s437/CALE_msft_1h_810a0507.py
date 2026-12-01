import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_len": (5, 60, "int"),
    "exit_bars_after_open": (1, 6, "int"),
}


def indicators(df, sma_len, exit_bars_after_open):
    close = df["close"]
    idx = df.index

    # --- Media móvil (usa solo barras pasadas, incluida la actual) ---
    sma = close.rolling(window=sma_len, min_periods=sma_len).mean()

    # --- Detección causal del cierre de sesión (sin mirar la barra siguiente) ---
    # La hora de sesión de cierre se infiere con un máximo expansivo de la hora
    # del día observada hasta la barra actual (inclusive). Como el horario de
    # mercado es fijo, tras el primer día esto converge a la hora real de cierre
    # y nunca usa información de barras futuras.
    hour = pd.Series(idx.hour, index=idx, dtype=float)
    expanding_max_hour = hour.expanding(min_periods=1).max()
    is_session_last_bar = (hour >= expanding_max_hour).astype(float)

    weekday = pd.Series(idx.dayofweek, index=idx)
    is_friday = (weekday == 4)
    is_last_bar_of_week = (is_session_last_bar == 1.0) & is_friday

    # --- Identificación de semana/día usando solo el calendario del índice ---
    iso = idx.isocalendar()
    week_key = pd.Series(
        iso["year"].astype(int).values * 100 + iso["week"].astype(int).values,
        index=idx,
    )
    prev_week_key = week_key.shift(1)  # mira hacia atrás (pasado), no al futuro
    is_first_bar_of_week = (week_key != prev_week_key)

    # Cierre del viernes de la semana actual, propagado hacia adelante solo
    # desde la barra anterior (shift(1) = pasado), nunca desde la barra actual
    # ni posteriores.
    friday_close_raw = close.where(is_last_bar_of_week)
    prev_week_friday_close = friday_close_raw.shift(1).ffill()

    weekly_return = close - prev_week_friday_close

    # Conteo causal de barras desde la apertura de la semana (cumcount no usa
    # información futura: en cada posición solo cuenta cuántas barras de esa
    # misma semana ya se vieron hasta ahora).
    bars_since_week_open = week_key.groupby(week_key.values).cumcount().astype(float)
    bars_since_week_open.index = idx

    # Día calendario de la barra y fecha en la que empezó la semana actual,
    # propagada hacia adelante desde la primera barra de la semana (pasado).
    date_vals = pd.Series(idx.date, index=idx)
    start_date = date_vals.where(is_first_bar_of_week).ffill()
    is_first_day_of_week = (date_vals == start_date).astype(float)

    out = pd.DataFrame(
        {
            "sma": sma,
            "is_last_bar_of_week": is_last_bar_of_week.astype(float),
            "prev_week_friday_close": prev_week_friday_close,
            "weekly_return": weekly_return,
            "bars_since_week_open": bars_since_week_open,
            "is_first_day_of_week": is_first_day_of_week,
        },
        index=idx,
    )
    return out


def generate_signals(df, sma_len, exit_bars_after_open):
    ind = indicators(df, sma_len, exit_bars_after_open)
    close = df["close"]

    valid_entry = ind["sma"].notna() & ind["prev_week_friday_close"].notna()

    entries = (
        (ind["is_last_bar_of_week"] == 1.0)
        & valid_entry
        & (close < ind["sma"])
        & (ind["weekly_return"] < 0)
    )

    exits = (
        (ind["is_first_day_of_week"] == 1.0)
        & (ind["bars_since_week_open"] == float(exit_bars_after_open))
    )

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits