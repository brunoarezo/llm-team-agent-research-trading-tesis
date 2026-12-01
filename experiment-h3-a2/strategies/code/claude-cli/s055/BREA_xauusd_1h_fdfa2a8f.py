import pandas as pd
import numpy as np

PARAM_SPACE = {
    "asia_end_hour": (5, 10, "int"),      # hora UTC en la que cierra el rango asiático y arranca la ventana de Londres
    "window_end_hour": (9, 15, "int"),    # hora UTC límite para buscar la ruptura
    "range_max_mult": (1.0, 3.0, "float"),# filtro de calidad: ancho máx. del rango asiático vs su media histórica
    "hold_max_hours": (2, 12, "int"),     # horas máximas en posición
    "buffer_mult": (0.05, 0.5, "float"),  # colchón de invalidación bajo el máximo del rango asiático
}

ASIA_START_HOUR = 0          # inicio fijo de la sesión asiática (00:00 UTC)
RANGE_LOOKBACK_SESSIONS = 20 # nº de sesiones previas usadas para el ancho medio del rango asiático
AMERICAS_CLOSE_HOUR = 21     # cierre forzoso aproximado de la sesión americana (21:00 UTC)


def _core(df, asia_end_hour, window_end_hour, range_max_mult, hold_max_hours, buffer_mult):
    idx = df.index
    hour = idx.hour
    date_series = pd.Series(idx.normalize(), index=idx)

    is_asia = (hour >= ASIA_START_HOUR) & (hour < asia_end_hour)

    high_masked = df["high"].where(is_asia)
    low_masked = df["low"].where(is_asia)

    # máximo/mínimo corriente dentro de la sesión asiática (causal: solo usa barras pasadas)
    asia_high_running = high_masked.groupby(date_series).cummax()
    asia_low_running = low_masked.groupby(date_series).cummin()

    # tras cerrar la sesión asiática, el último valor válido se mantiene constante (ffill causal, no usa datos futuros)
    asia_high = asia_high_running.groupby(date_series).ffill()
    asia_low = asia_low_running.groupby(date_series).ffill()
    asia_range = asia_high - asia_low

    # amplitud media de los rangos asiáticos de las últimas RANGE_LOOKBACK_SESSIONS sesiones (excluyendo la actual)
    daily_range = asia_range.groupby(date_series).last()
    avg_range_prev = daily_range.rolling(RANGE_LOOKBACK_SESSIONS, min_periods=5).mean().shift(1)
    avg_asia_range = date_series.map(avg_range_prev)

    quality_ok = pd.Series(True, index=idx)
    has_hist = avg_asia_range.notna()
    quality_ok.loc[has_hist] = asia_range[has_hist] <= (range_max_mult * avg_asia_range[has_hist])

    in_window = (hour >= asia_end_hour) & (hour < window_end_hour)
    raw_breakout = in_window & quality_ok & (df["close"] > asia_high)

    # como máximo una entrada por sesión: solo la primera barra de ruptura cuenta
    breakout_count = raw_breakout.groupby(date_series).cumsum()
    entries = (raw_breakout & (breakout_count == 1)).fillna(False)

    # hora del último entry de la sesión, mantenida constante hasta que ocurra (causal)
    entry_time = pd.Series(idx, index=idx).where(entries)
    last_entry_time = entry_time.groupby(date_series).ffill()
    has_position = last_entry_time.notna()

    hours_since_entry = (pd.Series(idx, index=idx) - last_entry_time).dt.total_seconds() / 3600.0
    time_exit = has_position & (hours_since_entry >= hold_max_hours)

    invalidation_level = asia_high - buffer_mult * asia_range
    price_exit = has_position & (df["close"] < invalidation_level)

    forced_close = has_position & (hour >= AMERICAS_CLOSE_HOUR)

    exits = (time_exit | price_exit | forced_close).fillna(False)

    return {
        "asia_high": asia_high,
        "asia_low": asia_low,
        "asia_range": asia_range,
        "avg_asia_range": avg_asia_range,
        "quality_ok": quality_ok.astype(float),
        "invalidation_level": invalidation_level,
        "hours_since_entry": hours_since_entry,
        "entries": entries,
        "exits": exits,
    }


def indicators(df, asia_end_hour, window_end_hour, range_max_mult, hold_max_hours, buffer_mult):
    c = _core(df, asia_end_hour, window_end_hour, range_max_mult, hold_max_hours, buffer_mult)
    return pd.DataFrame(
        {
            "asia_high": c["asia_high"],
            "asia_low": c["asia_low"],
            "asia_range": c["asia_range"],
            "avg_asia_range": c["avg_asia_range"],
            "quality_ok": c["quality_ok"],
            "invalidation_level": c["invalidation_level"],
            "hours_since_entry": c["hours_since_entry"],
        },
        index=df.index,
    )


def generate_signals(df, asia_end_hour, window_end_hour, range_max_mult, hold_max_hours, buffer_mult):
    c = _core(df, asia_end_hour, window_end_hour, range_max_mult, hold_max_hours, buffer_mult)
    return c["entries"], c["exits"]