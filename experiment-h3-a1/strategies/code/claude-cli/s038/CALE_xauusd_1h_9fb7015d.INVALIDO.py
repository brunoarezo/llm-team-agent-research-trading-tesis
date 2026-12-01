import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_gap": (0.1, 2.0, "float"),      # múltiplos de ATR exigidos al hueco bajista de reapertura
    "n_atr": (5, 30, "int"),           # barras para el rango verdadero medio (ATR horario)
    "n_tend": (10, 100, "int"),        # barras para la media móvil de tendencia estructural
    "hora_entrada": (0, 10, "int"),    # hora del índice (0-23) de la sesión asiática de entrada
    "hora_salida": (0, 16, "int"),     # hora del índice (0-23) del inicio de la sesión de Londres
}


def _week_id(df):
    """Identificador de semana ISO (año*100+semana), usado para agrupar cada
    tramo dominical-viernes sin depender de la hora exacta de reapertura."""
    iso = df.index.isocalendar()
    wid = iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)
    return pd.Series(wid.values, index=df.index)


def indicators(df, k_gap, n_atr, n_tend, hora_entrada, hora_salida):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    week_id = _week_id(df)
    is_new_week = week_id.ne(week_id.shift(1))  # primera barra de cada semana (reapertura)

    prev_close = close.shift(1)  # cierre del viernes visto desde la barra de reapertura
    gap_amount = prev_close - open_  # positivo = hueco bajista (concesión de liquidez)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()
    atr_prev = atr.shift(1)  # ATR conocido antes de la barra de reapertura, sin mirar el propio hueco

    sma_tend = close.rolling(n_tend, min_periods=n_tend).mean()

    week_group = week_id
    low_cummin = low.groupby(week_group).cummin()  # mínimo acumulado causal dentro de la semana
    friday_close_level = prev_close.where(is_new_week).groupby(week_group).ffill()

    pos_in_week = df.groupby(week_group).cumcount()

    out = pd.DataFrame(index=df.index)
    out["week_id"] = week_id.values
    out["is_new_week"] = is_new_week.astype(int)
    out["gap_amount"] = gap_amount
    out["atr_prev"] = atr_prev
    out["sma_tend"] = sma_tend
    out["low_cummin_week"] = low_cummin
    out["friday_close_level"] = friday_close_level
    out["pos_in_week"] = pos_in_week
    return out


def generate_signals(df, k_gap, n_atr, n_tend, hora_entrada, hora_salida):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, k_gap, n_atr, n_tend, hora_entrada, hora_salida)
    week_group = pd.Series(ind["week_id"].values, index=df.index)

    is_new_week = ind["is_new_week"].astype(bool)
    gap_amount = ind["gap_amount"]
    atr_prev = ind["atr_prev"]
    sma_tend = ind["sma_tend"]
    low_cummin = ind["low_cummin_week"]
    friday_close_level = ind["friday_close_level"]
    pos_in_week = ind["pos_in_week"]

    trend_up = close > sma_tend

    # La concesión existe (hueco bajista material) y es material dentro de la tendencia alcista
    gap_signal = is_new_week & (gap_amount >= k_gap * atr_prev) & trend_up
    gap_signal = gap_signal.fillna(False)

    # La señal de "hueco válido" permanece activa el resto de la semana desde la reapertura
    gap_active_week = gap_signal.groupby(week_group).cummax().astype(bool)

    entry_hour_match = (df.index.hour == hora_entrada)
    entry_candidate = gap_active_week & entry_hour_match
    # solo la primera coincidencia horaria tras la reapertura (el lunes, no días siguientes)
    entry_first = entry_candidate & (entry_candidate.groupby(week_group).cumsum() == 1)
    entries = entry_first.fillna(False)

    # posición (dentro de la semana) de la barra de entrada, congelada hacia adelante
    entry_pos_only = pos_in_week.where(entries)
    entry_pos_frozen = entry_pos_only.groupby(week_group).ffill()
    has_open_trade = entry_pos_frozen.notna()
    after_entry = has_open_trade & (pos_in_week > entry_pos_frozen)

    # salida temporal: primera coincidencia de hora_salida estrictamente posterior a la entrada
    exit_hour_match = (df.index.hour == hora_salida)
    exit_time_raw = exit_hour_match & after_entry
    exit_time_first = exit_time_raw & (exit_time_raw.groupby(week_group).cumsum() == 1)

    # salida anticipada: el precio recupera el cierre del viernes (cierra el hueco)
    gap_close_exit = (close >= friday_close_level) & after_entry

    # stop de protección: pierde el mínimo de la sesión asiática conocido al momento de entrar
    asian_low_only = low_cummin.where(entries)
    asian_low_frozen = asian_low_only.groupby(week_group).ffill()
    stop_loss_exit = (low < asian_low_frozen) & after_entry

    exits = exit_time_first.fillna(False) | gap_close_exit.fillna(False) | stop_loss_exit.fillna(False)

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits