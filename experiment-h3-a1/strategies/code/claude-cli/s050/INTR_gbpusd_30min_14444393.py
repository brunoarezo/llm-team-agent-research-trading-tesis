import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lookback": (10, 40, "int"),    # nº de sesiones pasadas para R20 y mediana de volumen
    "k_move": (0.3, 1.5, "float"),    # múltiplo de R20 exigido a la caída de la barra de entrada
    "vol_mult": (0.8, 2.0, "float"),  # múltiplo de la mediana de volumen exigido en la barra de entrada
    "k_stop": (0.5, 2.5, "float"),    # múltiplo de R20 usado como stop por debajo del precio de entrada
}


def _entry_slot_mask(df):
    """Marca la primera barra de cada día con hora de apertura >= 07:00 UTC."""
    hour_frac = df.index.hour + df.index.minute / 60.0
    ge7 = pd.Series(hour_frac >= 7.0, index=df.index)
    day_id = df.index.normalize()
    count_in_day = ge7.groupby(day_id).cumsum()
    return ge7 & (count_in_day == 1)


def _causal_slot_stat(series, slot_mask, window, how):
    """Estadístico causal calculado solo sobre las filas de slot_mask, usando
    únicamente las `window` observaciones anteriores (shift(1) antes de rolling
    evita usar la propia sesión actual). Devuelve una serie del mismo índice
    que `series`, con NaN fuera de slot_mask."""
    sub = series.where(slot_mask).dropna()
    if how == "mean":
        roll = sub.rolling(window, min_periods=window).mean().shift(1)
    else:
        roll = sub.rolling(window, min_periods=window).median().shift(1)
    out = pd.Series(np.nan, index=series.index)
    out.loc[roll.index] = roll.values
    return out


def indicators(df, n_lookback, k_move, vol_mult, k_stop):
    entry_mask = _entry_slot_mask(df)

    bar_range = df["high"] - df["low"]
    range20 = _causal_slot_stat(bar_range, entry_mask, n_lookback, "mean")
    median_vol = _causal_slot_stat(df["volume"], entry_mask, n_lookback, "median")

    bar_drop = df["open"] - df["close"]  # positivo si la barra es bajista
    move_ratio = bar_drop / range20
    volume_ratio = df["volume"] / median_vol

    day_id = df.index.normalize()

    # Precio de referencia "cierre asiático" = apertura de la barra de entrada,
    # propagado hacia adelante solo dentro del mismo día (sin usar futuro).
    asian_ref_raw = pd.Series(np.where(entry_mask, df["open"], np.nan), index=df.index)
    asian_ref = asian_ref_raw.groupby(day_id).ffill()

    entry_price_raw = pd.Series(np.where(entry_mask, df["close"], np.nan), index=df.index)
    entry_price = entry_price_raw.groupby(day_id).ffill()

    range20_at_entry_raw = pd.Series(np.where(entry_mask, range20, np.nan), index=df.index)
    range20_at_entry = range20_at_entry_raw.groupby(day_id).ffill()

    stop_level = entry_price - k_stop * range20_at_entry

    out = pd.DataFrame(index=df.index)
    out["entry_slot"] = entry_mask.astype(float)
    out["range20"] = range20
    out["median_vol20"] = median_vol
    out["bar_drop"] = bar_drop
    out["move_ratio"] = move_ratio
    out["volume_ratio"] = volume_ratio
    out["asian_ref"] = asian_ref
    out["entry_price"] = entry_price
    out["stop_level"] = stop_level
    return out


def generate_signals(df, n_lookback, k_move, vol_mult, k_stop):
    entry_mask = _entry_slot_mask(df)

    bar_range = df["high"] - df["low"]
    range20 = _causal_slot_stat(bar_range, entry_mask, n_lookback, "mean")
    median_vol = _causal_slot_stat(df["volume"], entry_mask, n_lookback, "median")

    bar_drop = df["open"] - df["close"]

    move_ok = bar_drop > (k_move * range20)
    vol_ok = df["volume"] > (vol_mult * median_vol)

    entries = entry_mask & move_ok & vol_ok & range20.notna() & median_vol.notna()
    entries = entries.fillna(False)

    day_id = df.index.normalize()

    entry_price_raw = pd.Series(np.where(entries, df["close"], np.nan), index=df.index)
    entry_price = entry_price_raw.groupby(day_id).ffill()

    range20_at_entry_raw = pd.Series(np.where(entries, range20, np.nan), index=df.index)
    range20_at_entry = range20_at_entry_raw.groupby(day_id).ffill()

    asian_ref_raw = pd.Series(np.where(entries, df["open"], np.nan), index=df.index)
    asian_ref = asian_ref_raw.groupby(day_id).ffill()

    stop_level = entry_price - k_stop * range20_at_entry

    has_position = entry_price.notna()

    # Salida por tiempo: barra de 30min que termina a las 12:00 UTC (empieza a las 11:30)
    time_exit = (df.index.hour == 11) & (df.index.minute == 30)

    # Salida por recuperación del cierre asiático previo (referencia 07:00 UTC)
    recovery_exit = (df["close"] >= asian_ref) & (~entries)

    # Salida por stop
    stop_exit = (df["low"] <= stop_level) & (~entries)

    exits = has_position & (time_exit | recovery_exit | stop_exit)
    exits = exits.fillna(False)

    return entries, exits