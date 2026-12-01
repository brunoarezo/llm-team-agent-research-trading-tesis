import pandas as pd
import numpy as np

PARAM_SPACE = {
    "asia_end_hour": (3, 9, "int"),
    "rango_frac": (0.3, 1.3, "float"),
    "n_rango": (5, 40, "int"),
    "hold_max": (4, 24, "int"),
    "hora_cierre": (12, 20, "int"),
}


def indicators(df, asia_end_hour, rango_frac, n_rango, hold_max, hora_cierre):
    hour = pd.Series(df.index.hour, index=df.index)
    day_key = pd.Series(df.index.normalize(), index=df.index)

    asia_mask = hour < asia_end_hour

    high_masked = df["high"].where(asia_mask)
    low_masked = df["low"].where(asia_mask)

    # Rango asiatico "en curso": maximo/minimo acumulado dentro del dia,
    # usando solo barras de sesion asiatica ya cerradas hasta la barra actual.
    high_asia = high_masked.groupby(day_key).transform(lambda s: s.expanding().max())
    low_asia = low_masked.groupby(day_key).transform(lambda s: s.expanding().min())

    range_asia = high_asia - low_asia
    stop_mid = (high_asia + low_asia) / 2.0

    # Rango asiatico final de cada dia (una fila por dia), y su media movil
    # calculada SOLO con dias anteriores (shift(1)) para el filtro de regimen.
    daily_high = high_masked.groupby(day_key).max()
    daily_low = low_masked.groupby(day_key).min()
    daily_range = daily_high - daily_low
    avg_range_prev_daily = daily_range.shift(1).rolling(n_rango, min_periods=n_rango).mean()
    avg_range_prev = day_key.map(avg_range_prev_daily)

    out = pd.DataFrame(index=df.index)
    out["high_asia"] = high_asia
    out["low_asia"] = low_asia
    out["range_asia"] = range_asia
    out["avg_range_prev"] = avg_range_prev
    out["stop_mid"] = stop_mid
    return out


def generate_signals(df, asia_end_hour, rango_frac, n_rango, hold_max, hora_cierre):
    ind = indicators(df, asia_end_hour, rango_frac, n_rango, hold_max, hora_cierre)

    hour = pd.Series(df.index.hour, index=df.index)
    day_key = pd.Series(df.index.normalize(), index=df.index)

    entry_start = asia_end_hour + 1
    entry_end_excl = asia_end_hour + 6

    in_window = (hour >= entry_start) & (hour < entry_end_excl)

    regime_ok = ind["range_asia"] < (rango_frac * ind["avg_range_prev"])
    regime_ok = regime_ok.fillna(False)

    breakout_raw = in_window & regime_ok & (df["close"] > ind["high_asia"])
    breakout_raw = breakout_raw.fillna(False)

    # Solo la primera ruptura valida de cada dia
    cum_breakouts = breakout_raw.groupby(day_key).cumsum()
    entries = breakout_raw & (cum_breakouts == 1)

    # Marca "en operacion" desde la barra de entrada hasta el final del dia
    in_trade = entries.groupby(day_key).cummax().astype(bool)
    bars_since_entry = in_trade.astype(int).groupby(day_key).cumsum()

    stop_hit = in_trade & (df["close"] < ind["stop_mid"])
    time_stop = in_trade & (bars_since_entry >= hold_max)
    forced_close = in_trade & (hour >= hora_cierre)

    exits = (stop_hit | time_stop | forced_close).fillna(False)
    entries = entries.fillna(False)

    return entries, exits