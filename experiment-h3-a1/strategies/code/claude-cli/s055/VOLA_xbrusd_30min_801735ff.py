import pandas as pd

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "k_breakout": (0.0, 0.6, "float"),
    "m_compression": (1.0, 6.0, "float"),
    "stop_frac": (0.2, 0.8, "float"),
}


def indicators(df, atr_period, k_breakout, m_compression, stop_frac):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # --- ATR(atr_period) sobre barras de 30min ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=int(atr_period), min_periods=int(atr_period)).mean()

    # --- Rango asiático (00:00-07:00 hora de servidor), calculado solo con
    # información ya vista (cummax/cummin dentro de la sesión asiática) y
    # propagado hacia adelante (ffill) dentro del mismo día una vez cerrada
    # la sesión asiática. Nunca se usa información del resto del día. ---
    day_key = df.index.normalize()
    hour = pd.Series(df.index.hour, index=df.index)
    asian_mask = hour < 7

    high_asian_only = high.where(asian_mask)
    low_asian_only = low.where(asian_mask)

    asian_high_running = high_asian_only.groupby(day_key).cummax()
    asian_low_running = low_asian_only.groupby(day_key).cummin()

    asian_high = asian_high_running.groupby(day_key).ffill()
    asian_low = asian_low_running.groupby(day_key).ffill()

    range_width = asian_high - asian_low
    breakout_level = asian_high + k_breakout * atr
    compression_threshold = m_compression * atr
    stop_level = asian_low + stop_frac * range_width

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["asian_high"] = asian_high
    out["asian_low"] = asian_low
    out["range_width"] = range_width
    out["breakout_level"] = breakout_level
    out["compression_threshold"] = compression_threshold
    out["stop_level"] = stop_level
    return out


def generate_signals(df, atr_period, k_breakout, m_compression, stop_frac):
    ind = indicators(df, atr_period, k_breakout, m_compression, stop_frac)
    close = df["close"]

    day_key = df.index.normalize()
    hour = pd.Series(df.index.hour, index=df.index)
    minute = pd.Series(df.index.minute, index=df.index)

    entry_window = (hour >= 7) & (hour < 15)
    session_end = (hour == 20) & (minute == 30)  # última barra de 30min antes de las 21:00

    valid = ind["atr"].notna() & ind["asian_high"].notna() & ind["asian_low"].notna()

    compressed = ind["range_width"] < ind["compression_threshold"]
    breakout = close > ind["breakout_level"]

    raw_entry = entry_window & valid & compressed & breakout

    # Solo se admite una entrada por día: nos quedamos con la primera barra
    # del día que cumple la condición (cumsum es estrictamente causal).
    entries_today_count = raw_entry.groupby(day_key).cumsum()
    entries = raw_entry & (entries_today_count == 1)
    entries = entries.fillna(False).astype(bool)

    stop_hit = (hour >= 7) & valid & (close < ind["stop_level"])
    exits = (stop_hit | session_end).fillna(False).astype(bool)

    return entries, exits