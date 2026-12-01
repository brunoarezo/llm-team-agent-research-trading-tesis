import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini_asia": (0, 10, "int"),
    "hora_fin_asia": (4, 16, "int"),
    "buffer_atr": (0.0, 1.0, "float"),
    "max_rango_atr": (1.0, 6.0, "float"),
    "hold_bars": (2, 20, "int"),
}

_ATR_N = 14  # ventana fija del ATR, no es parámetro libre


def _nucleo(df, hora_ini_asia, hora_fin_asia, buffer_atr, max_rango_atr):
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
    atr = tr.rolling(_ATR_N, min_periods=_ATR_N).mean()

    hour = df.index.hour
    day_key = df.index.floor("D")

    is_asian = pd.Series(
        (hour >= hora_ini_asia) & (hour < hora_fin_asia), index=df.index
    )

    high_masked = high.where(is_asian)
    low_masked = low.where(is_asian)

    # máximo/mínimo asiático: running max/min dentro del día (causal),
    # luego ffill dentro del mismo día para que quede fijo tras cerrar la ventana
    asian_high = high_masked.groupby(day_key).cummax().groupby(day_key).ffill()
    asian_low = low_masked.groupby(day_key).cummin().groupby(day_key).ffill()

    rango_asia = asian_high - asian_low
    breakout_level = asian_high + buffer_atr * atr
    rango_limit = max_rango_atr * atr

    core = pd.DataFrame(
        {
            "atr": atr,
            "is_asian": is_asian.astype(float),
            "asian_high": asian_high,
            "asian_low": asian_low,
            "rango_asia": rango_asia,
            "breakout_level": breakout_level,
            "rango_limit": rango_limit,
        },
        index=df.index,
    )
    return core, is_asian, day_key


def indicators(df, hora_ini_asia, hora_fin_asia, buffer_atr, max_rango_atr, hold_bars):
    core, _, _ = _nucleo(df, hora_ini_asia, hora_fin_asia, buffer_atr, max_rango_atr)
    return core


def generate_signals(df, hora_ini_asia, hora_fin_asia, buffer_atr, max_rango_atr, hold_bars):
    core, is_asian, day_key = _nucleo(
        df, hora_ini_asia, hora_fin_asia, buffer_atr, max_rango_atr
    )

    close = df["close"]

    valid_range = (core["rango_asia"] < core["rango_limit"]) & core["rango_asia"].notna()
    breakout = (close > core["breakout_level"]) & core["breakout_level"].notna()

    raw_entry = (~is_asian) & valid_range & breakout
    raw_entry = raw_entry.fillna(False)

    day_key_ser = pd.Series(day_key, index=df.index)
    entry_count_in_day = raw_entry.groupby(day_key_ser).cumsum()
    entries = (raw_entry & (entry_count_in_day == 1)).fillna(False).astype(bool)

    n = len(df)
    positions = np.arange(n)
    entry_positions = np.where(entries.values, positions.astype(float), np.nan)
    last_entry_pos = pd.Series(entry_positions, index=df.index).ffill()

    has_open_ref = last_entry_pos.notna()
    bars_since_entry = positions - last_entry_pos.fillna(0).values
    strictly_after_entry = positions > np.where(
        has_open_ref.values, last_entry_pos.values, -1
    )

    time_exit = (bars_since_entry >= hold_bars) & has_open_ref.values & strictly_after_entry
    invalidation_exit = (
        (close < core["asian_high"]).fillna(False).values
        & has_open_ref.values
        & strictly_after_entry
    )

    exits = pd.Series(time_exit | invalidation_exit, index=df.index).fillna(False).astype(bool)

    return entries, exits