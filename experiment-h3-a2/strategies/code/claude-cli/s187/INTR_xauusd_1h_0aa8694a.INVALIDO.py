import pandas as pd
import numpy as np
import math

# --- Definición fija de la estrategia (no son parámetros libres: son la
# definición del patrón, tomada literalmente de la idea) ---
US_OPEN_HOUR = 14     # primera barra de la sesión americana (14:00-15:00 UTC)
US_CLOSE_HOUR = 20    # última barra de la sesión americana (20:00-21:00 UTC)
ATR_PERIOD = 20        # ATR(20) diario

PARAM_SPACE = {
    "ret_thr": (0.0005, 0.01, "float"),     # umbral de retorno de la sesión americana
    "range_mult": (0.5, 3.0, "float"),      # múltiplo del ATR(20) diario que no debe superar el rango
    "entry_offset": (1, 6, "int"),          # horas tras el cierre americano (21:00 UTC) hasta la entrada
    "hold_bars": (1, 8, "int"),             # barras de 1h que se mantiene la posición
}


def _causal_broadcast(known_times, values, target_index):
    """Difunde valores 'conocidos' desde el instante known_times hacia
    adelante (ffill), sin nunca revelar el valor antes de que exista."""
    known_times = pd.DatetimeIndex(known_times)
    s = pd.Series(np.asarray(values, dtype=float), index=known_times)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    combined_index = target_index.union(s.index)
    filled = s.reindex(combined_index).ffill()
    return filled.reindex(target_index)


def _compute(df, ret_thr, range_mult, entry_offset, hold_bars):
    idx = df.index
    hours = idx.hour
    dates = idx.normalize()

    # --- ATR(20) diario, conocido al inicio del día (sin usar el propio día) ---
    daily = df.resample("1D").agg({"high": "max", "low": "min", "close": "last"})
    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr.rolling(ATR_PERIOD, min_periods=ATR_PERIOD).mean()
    atr_known_at_open = atr_daily.shift(1)  # disponible desde la medianoche del día D

    # --- Estadísticos de la sesión americana del día D (14:00-21:00 UTC) ---
    us_mask = (hours >= US_OPEN_HOUR) & (hours <= US_CLOSE_HOUR)
    open_masked = df["open"].where(hours == US_OPEN_HOUR)
    close_masked = df["close"].where(hours == US_CLOSE_HOUR)
    high_masked = df["high"].where(us_mask)
    low_masked = df["low"].where(us_mask)

    g_open = open_masked.groupby(dates).first()
    g_close = close_masked.groupby(dates).first()
    g_high = high_masked.groupby(dates).max()
    g_low = low_masked.groupby(dates).min()

    day_index = atr_known_at_open.index  # todas las fechas calendario del rango
    g_open = g_open.reindex(day_index)
    g_close = g_close.reindex(day_index)
    g_high = g_high.reindex(day_index)
    g_low = g_low.reindex(day_index)

    us_ret = g_close / g_open - 1.0
    us_range = g_high - g_low

    # El resultado de la sesión americana solo se conoce cuando su última
    # barra (US_CLOSE_HOUR) cierra, es decir a partir de la hora US_CLOSE_HOUR+1.
    known_time_session = day_index + pd.Timedelta(hours=US_CLOSE_HOUR + 1)
    # El ATR diario ya es conocido desde la apertura (medianoche) del día D.
    known_time_atr = day_index

    us_ret_c = _causal_broadcast(known_time_session, us_ret.values, idx)
    us_range_c = _causal_broadcast(known_time_session, us_range.values, idx)
    atr_c = _causal_broadcast(known_time_atr, atr_known_at_open.values, idx)

    range_limit_c = range_mult * atr_c

    cond = (us_ret > ret_thr) & (us_range <= (range_mult * atr_known_at_open))
    cond = cond.fillna(False)

    # Instante exacto de entrada: entry_offset horas tras el cierre americano (21:00 UTC)
    entry_ts = day_index + pd.Timedelta(hours=US_CLOSE_HOUR + 1 + entry_offset)
    entry_series = pd.Series(cond.values, index=entry_ts)
    entry_series = entry_series[~entry_series.index.duplicated(keep="last")]

    entries = entry_series.reindex(idx, fill_value=False).astype(bool)
    entries = pd.Series(entries.values, index=idx)

    exits = entries.shift(hold_bars)
    exits = exits.fillna(False).astype(bool)

    cont = pd.DataFrame(
        {
            "us_session_return": us_ret_c,
            "us_session_range": us_range_c,
            "atr20_daily": atr_c,
            "range_limit": range_limit_c,
        },
        index=idx,
    )

    return cont, entries, exits


def indicators(df, ret_thr, range_mult, entry_offset, hold_bars):
    cont, _, _ = _compute(df, ret_thr, range_mult, entry_offset, hold_bars)
    return cont


def generate_signals(df, ret_thr, range_mult, entry_offset, hold_bars):
    _, entries, exits = _compute(df, ret_thr, range_mult, entry_offset, hold_bars)
    return entries, exits