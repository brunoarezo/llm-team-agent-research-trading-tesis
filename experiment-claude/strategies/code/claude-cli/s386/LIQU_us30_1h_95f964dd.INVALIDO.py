import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "dia_sigma": (0.2, 3.0, "float"),
    "ma_period": (5, 20, "int"),
    "take_atr": (0.2, 3.0, "float"),
    "hold_bars": (1, 10, "int"),
}

_ATR_PERIOD = 20  # fijo, tal como especifica la idea: ATR(20) diario


def _daily_atr_shifted(df, atr_period):
    """ATR(20) diario, disponible al INICIO de cada día de trading (sin fuga)."""
    daily = df.resample("1D").agg({"high": "max", "low": "min", "close": "last"}).dropna()
    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr.rolling(atr_period, min_periods=atr_period).mean()
    # shift(1): el ATR usado en el día D es el calculado con información
    # hasta el cierre del día D-1 (ya conocido antes de que empiece D).
    atr_daily_shifted = atr_daily.shift(1)
    return atr_daily_shifted


def _common(df, ma_period):
    date_key = df.index.normalize()

    day_open = df.groupby(date_key)["open"].transform("first")
    cum_change = df["close"] - day_open
    # retorno acumulado del día "hasta la barra previa (cerrada)": se
    # desplaza una barra DENTRO del mismo día, nunca usa la barra actual.
    cum_change_prev = cum_change.groupby(date_key).shift(1)

    atr_daily_shifted = _daily_atr_shifted(df, _ATR_PERIOD)
    # Mapear el ATR diario (ya conocido al inicio del día) a cada barra
    # intradía de ese mismo día calendario.
    atr_mapped = atr_daily_shifted.reindex(date_key)
    atr_mapped.index = df.index
    atr_mapped = atr_mapped.ffill()

    media = df["close"].rolling(ma_period, min_periods=ma_period).mean()

    return day_open, cum_change, cum_change_prev, atr_mapped, media


def indicators(df, entry_hour, dia_sigma, ma_period, take_atr, hold_bars):
    day_open, cum_change, cum_change_prev, atr_mapped, media = _common(df, ma_period)

    out = pd.DataFrame(index=df.index)
    out["day_open"] = day_open
    out["cum_change"] = cum_change
    out["cum_change_prev"] = cum_change_prev
    out["atr_daily_shifted"] = atr_mapped
    out["media_close"] = media
    out["threshold_level"] = -dia_sigma * atr_mapped
    out["hour"] = df.index.hour.astype(float)
    return out


def generate_signals(df, entry_hour, dia_sigma, ma_period, take_atr, hold_bars):
    day_open, cum_change, cum_change_prev, atr_mapped, media = _common(df, ma_period)

    close = df["close"]
    hour = df.index.hour

    is_entry_hour = hour == entry_hour
    sell_pressure = cum_change_prev < (-dia_sigma * atr_mapped)
    below_media = close < media

    entries = (is_entry_hour & sell_pressure & below_media).fillna(False)

    # --- Gestión causal de la posición (sin usar datos futuros) ---
    n = len(df)
    positions = np.arange(n)

    entry_pos_raw = np.where(entries.values, positions, np.nan)
    entry_pos = pd.Series(entry_pos_raw, index=df.index).ffill()
    bars_since_entry = pd.Series(positions, index=df.index) - entry_pos

    entry_close_raw = np.where(entries.values, close.values, np.nan)
    entry_close = pd.Series(entry_close_raw, index=df.index).ffill()

    has_entry = entry_pos.notna()
    after_entry = has_entry & (bars_since_entry > 0)

    exit_hold = after_entry & (bars_since_entry == hold_bars)
    exit_tp = after_entry & (close > (entry_close + take_atr * atr_mapped))

    exits = (exit_hold | exit_tp).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits