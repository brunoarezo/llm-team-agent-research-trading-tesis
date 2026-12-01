import pandas as pd
import numpy as np

PARAM_SPACE = {
    "block_days": (1, 4, "int"),                # tamaño de la ventana lunes.. (en días calendario) donde se permite abrir
    "entry_return_threshold": (-0.05, 0.02, "float"),  # umbral de retorno semanal previo para considerarlo "débil"
    "exit_buffer": (0.0, 0.03, "float"),         # colchón bajo el mínimo de la semana previa para el stop
    "H": (3, 12, "int"),                         # barras de 4h que se mantiene la posición como máximo
}


def _weekly_context(df):
    """Construye, por barra, el retorno y el mínimo de la SEMANA ANTERIOR ya cerrada,
    y cuántos días calendario han pasado desde el lunes de la semana en curso.
    Todo se calcula agregando cada semana sobre sus propias barras (no sobre el futuro)
    y luego se traslada una semana hacia adelante (shift a nivel semanal), por lo que
    para cualquier barra solo se usa información de semanas ya finalizadas."""
    iso = df.index.isocalendar()
    week_id = iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)
    weekday = df.index.weekday  # lunes = 0

    weekly = pd.DataFrame({
        "week_open": df["open"],
        "week_close": df["close"],
        "week_low": df["low"],
    }, index=df.index)
    weekly["week_id"] = week_id.values

    agg = weekly.groupby("week_id").agg(
        week_open=("week_open", "first"),
        week_close=("week_close", "last"),
        week_low=("week_low", "min"),
    ).sort_index()

    agg["week_return"] = (agg["week_close"] - agg["week_open"]) / agg["week_open"]
    # Estadísticos de la semana anterior, disponibles ya al inicio de la semana actual
    agg["prev_week_return"] = agg["week_return"].shift(1)
    agg["prev_week_low"] = agg["week_low"].shift(1)

    prev_return = week_id.map(agg["prev_week_return"]).astype(float)
    prev_low = week_id.map(agg["prev_week_low"]).astype(float)
    prev_return.index = df.index
    prev_low.index = df.index

    days_since_week_start = pd.Series(weekday, index=df.index).astype(float)

    return prev_return, prev_low, days_since_week_start


def indicators(df, block_days, entry_return_threshold, exit_buffer, H):
    prev_week_return, prev_week_low, days_since_week_start = _weekly_context(df)

    stop_level = prev_week_low * (1.0 - exit_buffer)

    out = pd.DataFrame(index=df.index)
    out["prev_week_return"] = prev_week_return
    out["prev_week_low"] = prev_week_low
    out["days_since_week_start"] = days_since_week_start
    out["stop_level"] = stop_level
    out["entry_threshold"] = entry_return_threshold
    return out


def generate_signals(df, block_days, entry_return_threshold, exit_buffer, H):
    ind = indicators(df, block_days, entry_return_threshold, exit_buffer, H)

    close = df["close"]
    prev_week_return = ind["prev_week_return"]
    prev_week_low = ind["prev_week_low"]
    days_since_week_start = ind["days_since_week_start"]
    stop_level = ind["stop_level"]

    have_context = prev_week_return.notna() & prev_week_low.notna()

    in_window = days_since_week_start < float(block_days)
    weak_prev_week = prev_week_return < entry_return_threshold
    above_prev_low = close > prev_week_low

    entry_candidate = (
        have_context
        & in_window
        & weak_prev_week
        & above_prev_low
    ).fillna(False)

    # Solo la primera barra que cumple la condición dentro del bloque lunes-... dispara
    # la entrada (evita reabrir varias veces la misma operación semanal).
    iso = df.index.isocalendar()
    week_id = iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)
    week_id.index = df.index
    cum_in_week = entry_candidate.groupby(week_id).cumsum()
    entries = entry_candidate & (cum_in_week == 1)

    # Salida por tiempo: exactamente H barras después de cada entrada (causal, usa solo pasado).
    time_exit = entries.shift(H, fill_value=False)

    # Salida anticipada por stop: el precio cae por debajo del mínimo de la semana previa
    # (con colchón opcional).
    stop_exit = (close < stop_level).fillna(False)

    exits = (time_exit | stop_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits