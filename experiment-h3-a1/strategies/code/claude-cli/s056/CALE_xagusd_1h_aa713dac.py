import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_weeks": (6, 30, "int"),        # nº de lunes previos usados para la distribución de actividad
    "p_act": (0.10, 0.50, "float"),   # percentil de "actividad seca" (volumen de tics del lunes)
    "hold_bars": (2, 36, "int"),      # barras (horas) que se mantiene la posición tras la entrada
    "london_hour": (2, 14, "int"),    # hora fija (UTC) de apertura de sesión de Londres
}


def _daily_context(df, n_weeks, p_act):
    """Construye, de forma causal, el volumen de tics del último lunes cerrado
    y el umbral de percentil calculado sobre los N lunes previos a ese lunes.
    Todo queda disponible recién a partir del día siguiente al lunes evaluado."""
    volume = df["volume"].astype(float)
    day = pd.Index(df.index.normalize())

    # volumen total por día calendario (solo se usará desplazado hacia el futuro,
    # nunca en el propio día al que corresponde)
    daily_volume = volume.groupby(day).sum().sort_index()
    dow_daily = daily_volume.index.dayofweek
    is_monday_daily = pd.Series(dow_daily == 0, index=daily_volume.index)

    monday_only = daily_volume.where(is_monday_daily)          # NaN salvo en lunes
    monday_series = monday_only.dropna()

    min_periods = max(3, n_weeks // 2)
    monday_threshold = (
        monday_series.shift(1)                                  # excluye el lunes actual
        .rolling(window=n_weeks, min_periods=min_periods)
        .quantile(p_act)
    )

    threshold_daily = pd.Series(np.nan, index=daily_volume.index)
    threshold_daily.loc[monday_threshold.index] = monday_threshold.values

    # se "publican" el lunes cerrado y su umbral a partir del día siguiente (martes)
    last_monday_volume = monday_only.shift(1).ffill()
    last_monday_threshold = threshold_daily.shift(1).ffill()

    low_activity_daily = (last_monday_volume < last_monday_threshold).fillna(False)

    return day, daily_volume, last_monday_volume, last_monday_threshold, low_activity_daily


def indicators(df, n_weeks, p_act, hold_bars, london_hour):
    idx = df.index
    volume = df["volume"].astype(float)

    day, daily_volume, last_monday_volume, last_monday_threshold, low_activity_daily = _daily_context(
        df, n_weeks, p_act
    )

    # mapear series diarias (causales) a cada barra horaria del día correspondiente
    last_monday_volume_hourly = last_monday_volume.reindex(day)
    last_monday_volume_hourly.index = idx

    last_monday_threshold_hourly = last_monday_threshold.reindex(day)
    last_monday_threshold_hourly.index = idx

    low_activity_hourly = low_activity_daily.reindex(day)
    low_activity_hourly.index = idx

    # volumen acumulado dentro del día en curso, hasta la barra actual (100% causal)
    cum_day_volume = volume.groupby(day).cumsum()

    hour_of_day = pd.Series(idx.hour, index=idx).astype(float)
    day_of_week = pd.Series(idx.dayofweek, index=idx).astype(float)
    is_target_hour = (hour_of_day == london_hour).astype(float)
    is_tuesday = (day_of_week == 1).astype(float)

    out = pd.DataFrame(
        {
            "cum_day_volume": cum_day_volume,
            "last_monday_volume": last_monday_volume_hourly.astype(float),
            "last_monday_threshold": last_monday_threshold_hourly.astype(float),
            "low_activity_flag": low_activity_hourly.astype(float),
            "hour_of_day": hour_of_day,
            "day_of_week": day_of_week,
            "is_target_hour": is_target_hour,
            "is_tuesday": is_tuesday,
        },
        index=idx,
    )
    return out


def generate_signals(df, n_weeks, p_act, hold_bars, london_hour):
    ind = indicators(df, n_weeks, p_act, hold_bars, london_hour)

    entries = (
        (ind["is_tuesday"] > 0.5)
        & (ind["is_target_hour"] > 0.5)
        & (ind["low_activity_flag"] > 0.5)
    )
    entries = entries.fillna(False).astype(bool)

    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits