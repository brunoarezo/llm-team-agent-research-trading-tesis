import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_q": (0.2, 1.5, "float"),
    "vol_q": (0.2, 1.5, "float"),
    "lookback": (10, 60, "int"),
    "hold_bars": (1, 10, "int"),
}


def _broadcast_daily(daily_series, bar_dates):
    """Alinea una serie indexada por día (una fila por fecha) a nivel de barra,
    emparejando cada barra con el valor de su propia fecha. No introduce
    información nueva: solo repite, para cada barra, el valor ya calculado
    para el día al que pertenece esa barra."""
    return pd.Series(bar_dates).map(daily_series).to_numpy()


def indicators(df, range_q, vol_q, lookback, hold_bars):
    bar_dates = df.index.normalize()

    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Agregados por día de negociación: cada fila de estas tablas usa
    # únicamente las barras de ESE día (no de otros días).
    daily_high = high.groupby(bar_dates).max()
    daily_low = low.groupby(bar_dates).min()
    daily_volume = volume.groupby(bar_dates).sum()
    daily_range = daily_high - daily_low

    # Mediana histórica: en la fila del día D solo entran días estrictamente
    # anteriores a D (shift(1) antes del rolling), nunca el propio día D.
    daily_median_range = daily_range.shift(1).rolling(lookback, min_periods=lookback).median()
    daily_median_vol = daily_volume.shift(1).rolling(lookback, min_periods=lookback).median()

    daily_range_ratio = daily_range / daily_median_range
    daily_vol_ratio = daily_volume / daily_median_vol

    # "Día D fue de contracción": usa el rango/volumen COMPLETO de D (solo
    # conocido al cerrar D) frente a la mediana de los días anteriores a D.
    daily_quiet = ((daily_range_ratio < range_q) & (daily_vol_ratio < vol_q)).astype(float)

    # Antes de exponer estos valores a nivel de barra, se retrasan un día
    # completo (shift(1) sobre la tabla diaria). Así, cualquier barra del
    # día D solo ve información que ya estaba cerrada y disponible al
    # terminar el día D-1: nada del propio día D en curso.
    exp_range = daily_range.shift(1)
    exp_volume = daily_volume.shift(1)
    exp_median_range = daily_median_range.shift(1)
    exp_median_vol = daily_median_vol.shift(1)
    exp_range_ratio = daily_range_ratio.shift(1)
    exp_vol_ratio = daily_vol_ratio.shift(1)
    exp_quiet_prev_day = daily_quiet.shift(1)

    out = pd.DataFrame(index=df.index)
    out["day_range"] = _broadcast_daily(exp_range, bar_dates)
    out["day_volume"] = _broadcast_daily(exp_volume, bar_dates)
    out["median_range"] = _broadcast_daily(exp_median_range, bar_dates)
    out["median_vol"] = _broadcast_daily(exp_median_vol, bar_dates)
    out["range_ratio"] = _broadcast_daily(exp_range_ratio, bar_dates)
    out["vol_ratio"] = _broadcast_daily(exp_vol_ratio, bar_dates)
    out["quiet_prev_day"] = _broadcast_daily(exp_quiet_prev_day, bar_dates)

    # Posición de la barra dentro de su propio día (1, 2, 3, ...). cumcount()
    # solo mira hacia atrás dentro del grupo, nunca hacia adelante.
    out["bar_num_in_day"] = df.groupby(bar_dates).cumcount().to_numpy() + 1

    return out


def generate_signals(df, range_q, vol_q, lookback, hold_bars):
    ind = indicators(df, range_q, vol_q, lookback, hold_bars)

    is_first_bar_of_day = ind["bar_num_in_day"] == 1
    quiet_prev_day = ind["quiet_prev_day"].fillna(0.0) > 0.5

    # Entrada en la primera barra disponible del día siguiente a un día
    # completo de contracción de actividad (aproximación operable del
    # "cierre europeo" del día tranquilo, ya que ese cierre solo puede
    # confirmarse una vez conocido el primer dato del día siguiente).
    entries = (is_first_bar_of_day & quiet_prev_day).fillna(False)

    # Salida en el cierre de la barra número hold_bars del día en curso,
    # sin condición adicional, tal como pide la idea.
    exits = (ind["bar_num_in_day"] == hold_bars).fillna(False)

    return entries, exits