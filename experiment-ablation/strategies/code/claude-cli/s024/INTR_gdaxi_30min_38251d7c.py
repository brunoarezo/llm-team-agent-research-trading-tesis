import pandas as pd
import numpy as np

# Periodo de ATR fijo (30min barras) tal como especifica la idea: ATR(20 barras de 30min).
# No es un parámetro libre porque la idea lo fija explícitamente.
ATR_PERIOD = 20

PARAM_SPACE = {
    "gap_threshold": (0.0005, 0.0045, "float"),   # umbral de retorno nocturno (en fracción, p.ej. 0.0025 = 0.25%)
    "range_mult": (0.5, 1.9, "float"),            # múltiplo del rango medio de aperturas europeas
    "lookback_days": (10, 30, "int"),             # nº de sesiones previas para la media de rango de apertura
    "hold_bars": (2, 10, "int"),                  # nº de barras de 30min para el cierre por tiempo
    "atr_mult": (0.5, 2.5, "float"),               # múltiplo de ATR(20) para el stop de pérdida
}


def _session_building_blocks(df, lookback_days):
    """Construye las series causales compartidas por indicators() y generate_signals()."""
    close = df["close"]
    high = df["high"]
    low = df["low"]

    day = pd.Series(df.index, index=df.index).dt.normalize()
    first_of_day = day.ne(day.shift(1))

    prev_close = close.shift(1)
    r = close / prev_close - 1

    rng = high - low
    fb_only = rng.where(first_of_day).dropna()
    # Media móvil de las últimas `lookback_days` sesiones, excluyendo la sesión actual
    # (el .shift(1) desplaza la ventana un paso hacia atrás en la serie de aperturas diarias).
    fb_avg = fb_only.rolling(window=lookback_days, min_periods=lookback_days).mean().shift(1)

    avg_range = pd.Series(np.nan, index=df.index)
    avg_range.loc[fb_avg.index] = fb_avg.values
    avg_range = avg_range.ffill()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=ATR_PERIOD, min_periods=ATR_PERIOD).mean()

    return first_of_day, prev_close, r, rng, avg_range, atr


def indicators(df, gap_threshold, range_mult, lookback_days, hold_bars, atr_mult):
    first_of_day, prev_close, r, rng, avg_range, atr = _session_building_blocks(df, lookback_days)

    potential_stop = df["close"] - atr_mult * atr

    out = pd.DataFrame(index=df.index)
    out["first_of_day"] = first_of_day.astype(float)
    out["prev_close"] = prev_close
    out["overnight_return"] = r
    out["opening_range"] = rng
    out["avg_opening_range"] = avg_range
    out["atr"] = atr
    out["potential_stop_level"] = potential_stop
    return out


def generate_signals(df, gap_threshold, range_mult, lookback_days, hold_bars, atr_mult):
    first_of_day, prev_close, r, rng, avg_range, atr = _session_building_blocks(df, lookback_days)

    entries = first_of_day & (r < -gap_threshold) & (rng > range_mult * avg_range)
    entries = entries.fillna(False).astype(bool)

    entry_id = entries.cumsum()

    entry_price = df["close"].where(entries).groupby(entry_id).transform("first")
    entry_atr = atr.where(entries).groupby(entry_id).transform("first")
    recovery_level = prev_close.where(entries).groupby(entry_id).transform("first")
    stop_level = entry_price - atr_mult * entry_atr

    bars_since_entry = df["close"].groupby(entry_id).cumcount()
    active = entry_id > 0

    time_exit = active & (bars_since_entry == hold_bars)
    recovery_exit = active & (bars_since_entry >= 1) & (df["close"] >= recovery_level)
    stop_exit = active & (bars_since_entry >= 1) & (df["low"] <= stop_level)

    cond = (time_exit | recovery_exit | stop_exit).fillna(False)

    # Solo la primera condición cumplida por operación se marca como salida.
    exits = cond & (cond.groupby(entry_id).cumsum() == 1)
    exits = exits.fillna(False).astype(bool)

    return entries, exits