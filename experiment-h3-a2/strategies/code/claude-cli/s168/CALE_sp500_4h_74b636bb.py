import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (10, 100, "int"),
    "entry_days": (1, 5, "int"),
    "exit_offset": (0, 8, "int"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, trend_n, entry_days, exit_offset, hold_max):
    idx = df.index
    close = df["close"]

    # --- Calendario de la "semana de vencimiento" ---
    # Cálculo puramente aritmético sobre la fecha de cada barra (no usa
    # precios de otras barras ni datos futuros): fecha del viernes de la
    # misma semana ISO que la barra actual.
    weekday = pd.Series(idx.dayofweek, index=idx)  # 0=lunes ... 6=domingo
    dates = pd.Series(idx.normalize(), index=idx)
    friday_date = dates + pd.to_timedelta(4 - weekday, unit="D")
    is_expiry_week = ((friday_date.dt.day >= 15) & (friday_date.dt.day <= 21)).astype(int)

    # --- Primer bar de cada día (para detectar cambios de sesión), causal ---
    new_day = (dates != dates.shift(1)).astype(int)
    if len(new_day) > 0:
        new_day.iloc[0] = 1

    # --- Identificador de semana ISO ---
    iso = idx.isocalendar()
    week_id = pd.Series(iso["year"].values.astype(np.int64) * 100 + iso["week"].values.astype(np.int64), index=idx)

    # --- Rango del día de trading dentro de la semana (0 = primer día hábil
    # de la semana, ya sea lunes o el primer día hábil si lunes es festivo).
    # Se calcula con cumsum, que sólo acumula barras pasadas y la actual:
    # es causal, no usa información de barras futuras.
    day_rank = new_day.groupby(week_id).cumsum() - 1

    # --- Filtro de tendencia de fondo ---
    sma_trend = close.rolling(window=trend_n, min_periods=trend_n).mean()

    out = pd.DataFrame(index=idx)
    out["sma_trend"] = sma_trend
    out["is_expiry_week"] = is_expiry_week
    out["day_rank"] = day_rank
    out["new_day"] = new_day
    out["week_id"] = week_id
    return out


def generate_signals(df, trend_n, entry_days, exit_offset, hold_max):
    ind = indicators(df, trend_n, entry_days, exit_offset, hold_max)
    close = df["close"]

    is_expiry_week = ind["is_expiry_week"] == 1
    day_rank = ind["day_rank"]
    new_day = ind["new_day"] == 1
    sma_trend = ind["sma_trend"]

    # Filtro de tendencia evaluado con la barra PREVIA ya cerrada (shift(1)),
    # nunca con la barra actual.
    trend_ok = (close.shift(1) > sma_trend.shift(1)).fillna(False)

    # Ventana de entrada: lunes (o primer día hábil) hasta entry_days días
    # hábiles de la semana de vencimiento.
    in_entry_window = is_expiry_week & (day_rank >= 0) & (day_rank < entry_days)
    entries = (in_entry_window & trend_ok).fillna(False)

    # --- Ancla de salida "miércoles" = 3er día hábil de la semana (day_rank==2),
    # robusta a festivos. Se cuentan las barras transcurridas desde esa barra
    # ancla de forma puramente causal (cumsum/cumcount sólo usan pasado+actual).
    wed_marker = (is_expiry_week & (day_rank == 2)).astype(int)
    wed_block = wed_marker.cumsum()
    bars_since_wed = wed_block.groupby(wed_block).cumcount()
    exit_wed_offset = (wed_block > 0) & (bars_since_wed == exit_offset)

    # --- Salida por tiempo máximo en la posición desde cada entrada, contada
    # también de forma causal (no requiere conocer entradas futuras).
    entries_int = entries.astype(int)
    entry_block = entries_int.cumsum()
    bars_since_entry = entry_block.groupby(entry_block).cumcount()
    exit_holdmax = (entry_block > 0) & (bars_since_entry == hold_max)

    # --- Salida obligatoria antes del cierre del jueves previo al vencimiento:
    # se fuerza en la primera barra del 4º día hábil de la semana (day_rank==3),
    # calculado únicamente con calendario, no con precios futuros.
    forced_exit = is_expiry_week & (day_rank == 3) & new_day

    exits = (exit_wed_offset | exit_holdmax | forced_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits