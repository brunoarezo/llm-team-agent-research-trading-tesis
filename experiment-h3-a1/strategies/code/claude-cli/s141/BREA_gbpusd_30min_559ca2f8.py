import pandas as pd
import numpy as np

# --- Constantes estructurales de sesión (no son parámetros libres) ---
# Apertura de Londres asumida en hora del índice del dataframe (UTC aprox).
LONDON_OPEN_HOUR = 8          # 08:00 -> comienzo del rango de apertura
SESSION_END_HOUR = 16         # 16:00 -> barra de cierre de la sesión europea
SESSION_END_MINUTE = 0

PARAM_SPACE = {
    "k_range_bars": (1, 6, "int"),                # nº de barras de 30min que definen el rango de apertura de Londres
    "buffer_atr": (0.0, 1.5, "float"),             # margen de ruptura sobre el máximo del rango, en múltiplos de ATR
    "atr_n": (5, 30, "int"),                       # período del ATR
    "hold_bars": (2, 20, "int"),                   # nº máximo de barras en la operación tras la entrada
    "max_entry_bars_after_range": (2, 20, "int"),  # ventana (en barras) tras formarse el rango durante la que se permite entrar
}


def _session_building_blocks(df, k_range_bars):
    """Bloques causales comunes: día calendario, minuto del día, y flags de rango."""
    day = pd.Series(df.index.date, index=df.index)
    minute_of_day = pd.Series(df.index.hour * 60 + df.index.minute, index=df.index)

    k = int(k_range_bars)
    london_open_minute = LONDON_OPEN_HOUR * 60
    range_slot_minutes = [london_open_minute + 30 * i for i in range(k)]
    is_range_bar = minute_of_day.isin(range_slot_minutes)

    range_bar_count = is_range_bar.astype(int).groupby(day).cumsum()
    prev_count = range_bar_count.groupby(day).shift(1).fillna(0)
    range_ready = prev_count >= k  # True desde la barra siguiente a completarse el rango (usa solo pasado)

    bars_since_ready = range_ready.astype(int).groupby(day).cumsum()

    session_end_minute = SESSION_END_HOUR * 60 + SESSION_END_MINUTE
    is_session_end_bar = minute_of_day == session_end_minute

    return day, is_range_bar, range_ready, bars_since_ready, is_session_end_bar


def indicators(df, k_range_bars, buffer_atr, atr_n, hold_bars, max_entry_bars_after_range):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=int(atr_n), min_periods=int(atr_n)).mean()

    day, is_range_bar, range_ready, bars_since_ready, is_session_end_bar = _session_building_blocks(
        df, k_range_bars
    )

    masked_high = high.where(is_range_bar)
    masked_low = low.where(is_range_bar)
    range_high = masked_high.groupby(day).transform(lambda s: s.cummax().ffill())
    range_low = masked_low.groupby(day).transform(lambda s: s.cummin().ffill())

    breakout_level = range_high + buffer_atr * atr
    breakout_distance = close - breakout_level

    entry_window = range_ready & (bars_since_ready <= int(max_entry_bars_after_range))

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["range_high"] = range_high
    out["range_low"] = range_low
    out["breakout_level"] = breakout_level
    out["breakout_distance"] = breakout_distance
    out["entry_window"] = entry_window.astype(float)
    out["bars_since_ready"] = bars_since_ready.astype(float)
    out["is_session_end_bar"] = is_session_end_bar.astype(float)
    out["hold_bars_param"] = float(hold_bars)
    return out


def generate_signals(df, k_range_bars, buffer_atr, atr_n, hold_bars, max_entry_bars_after_range):
    ind = indicators(df, k_range_bars, buffer_atr, atr_n, hold_bars, max_entry_bars_after_range)
    day = pd.Series(df.index.date, index=df.index)

    entry_window_bool = ind["entry_window"] > 0.5
    breakout_condition = df["close"] > ind["breakout_level"]
    has_valid_levels = ind["range_high"].notna() & ind["atr"].notna()

    candidate = entry_window_bool & breakout_condition & has_valid_levels

    # Solo una entrada por día: nos quedamos con la primera barra candidata de cada sesión.
    candidate_cumsum = candidate.astype(int).groupby(day).cumsum()
    entries = candidate & (candidate_cumsum == 1)
    entries = entries.fillna(False)

    # Barras transcurridas desde la última entrada, calculado de forma causal (solo pasado).
    positions = np.arange(len(df))
    entry_pos = pd.Series(np.where(entries.values, positions, np.nan), index=df.index)
    last_entry_pos = entry_pos.ffill()
    bars_since_entry = positions - last_entry_pos.values
    has_open_ref = ~np.isnan(bars_since_entry)
    hold_exit = pd.Series(has_open_ref & (bars_since_entry >= int(hold_bars)), index=df.index)

    # Stop estructural: cierre por debajo del mínimo del rango de apertura.
    stop_exit = (df["close"] < ind["range_low"]).fillna(False)

    # Salida forzada al cierre de la sesión europea.
    session_end_exit = ind["is_session_end_bar"] > 0.5

    exits = (hold_exit | stop_exit | session_end_exit).fillna(False)

    return entries, exits