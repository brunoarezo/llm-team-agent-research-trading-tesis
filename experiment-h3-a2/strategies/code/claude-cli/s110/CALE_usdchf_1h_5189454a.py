import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_viernes": (12, 22, "int"),     # hora del servidor para evaluar/entrar el viernes
    "hora_lunes": (0, 10, "int"),        # hora del servidor para salir el lunes
    "caida_min": (0.0005, 0.01, "float"),  # caida minima de la sesion del viernes (fraccion)
    "vol_mult": (1.0, 3.0, "float"),     # multiplicador maximo sobre la mediana del rango semanal
    "lookback_weeks": (10, 40, "int"),   # ventana de semanas para la mediana de rango
}


def _week_id(index):
    iso = index.isocalendar()
    return iso["year"].astype(int) * 100 + iso["week"].astype(int)


def indicators(df, hora_viernes, hora_lunes, caida_min, vol_mult, lookback_weeks):
    idx = df.index

    # Retorno de la sesion del viernes: desde la apertura del dia (ya conocida)
    # hasta el cierre de la barra actual. No usa nada posterior a la barra.
    day_open = df.groupby(idx.date)["open"].transform("first")
    friday_return = (df["close"] - day_open) / day_open

    # Rango de la semana en curso, acumulado causalmente (cummax/cummin dentro
    # de la semana, nunca usa barras futuras de esa misma semana).
    week_id = _week_id(idx)
    week_high_running = df.groupby(week_id)["high"].cummax()
    week_low_running = df.groupby(week_id)["low"].cummin()
    week_range_running = week_high_running - week_low_running

    # Rango final de cada semana (se usa solo para semanas YA completadas,
    # nunca para la semana en curso: ver el shift(1) mas abajo).
    week_final_range = (
        df.groupby(week_id)["high"].transform("max")
        - df.groupby(week_id)["low"].transform("min")
    )
    weekly_series = week_final_range.groupby(week_id).first()
    min_p = max(4, lookback_weeks // 3)
    weekly_median_hist = (
        weekly_series.rolling(lookback_weeks, min_periods=min_p).median().shift(1)
    )
    median_range_ref = week_id.map(weekly_median_hist)

    vol_ratio = week_range_running / median_range_ref

    out = pd.DataFrame(index=df.index)
    out["friday_return"] = friday_return
    out["week_range_running"] = week_range_running
    out["median_range_ref"] = median_range_ref
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, hora_viernes, hora_lunes, caida_min, vol_mult, lookback_weeks):
    ind = indicators(df, hora_viernes, hora_lunes, caida_min, vol_mult, lookback_weeks)
    idx = df.index
    dow = idx.dayofweek
    hour = idx.hour

    is_friday_hour = (dow == 4) & (hour == hora_viernes)
    friday_drop = ind["friday_return"] < -caida_min
    vol_ok = ind["vol_ratio"] <= vol_mult

    entries = (is_friday_hour & friday_drop & vol_ok).fillna(False)

    week_id = _week_id(idx)
    is_first_bar_of_week = week_id.ne(week_id.shift(1))

    exit_monday_exact = (dow == 0) & (hour == hora_lunes)
    # Lunes ausente por completo (festivo): el mercado reabre otro dia.
    exit_monday_missing = is_first_bar_of_week & (dow != 0)
    # Lunes presente pero la barra de hora_lunes no existe (reapertura tardia).
    exit_monday_late = is_first_bar_of_week & (dow == 0) & (hour > hora_lunes)

    exits = (exit_monday_exact | exit_monday_missing | exit_monday_late).fillna(False)

    return entries.astype(bool), exits.astype(bool)