import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "gap_atr": (0.15, 1.5, "float"),
    "atr_period": (5, 30, "int"),
    "hold_bars": (1, 8, "int"),
    "midpoint_buffer": (-0.2, 0.4, "float"),
}


def _daily_context(df, atr_period):
    """Devuelve (day_key, prev_close_por_dia, atr_por_dia) usando solo
    información hasta el cierre del día anterior. day_key es un DatetimeIndex
    normalizado (una fecha por barra) que sirve para agrupar/mapear."""
    day_key = df.index.normalize()

    daily_high = df["high"].groupby(day_key).max()
    daily_low = df["low"].groupby(day_key).min()
    daily_close = df["close"].groupby(day_key).last()

    prev_close = daily_close.shift(1)  # close del día d-1, alineado al día d
    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_close).abs(),
            (daily_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_hasta_hoy = tr.rolling(atr_period, min_periods=atr_period).mean()
    # ATR conocido "hasta el día anterior" respecto del día d
    atr_prev = atr_hasta_hoy.shift(1)

    return day_key, prev_close, atr_prev


def indicators(df, gap_atr, atr_period, hold_bars, midpoint_buffer):
    day_key, prev_close_daily, atr_daily = _daily_context(df, atr_period)

    prev_close_bar = pd.Series(day_key.map(prev_close_daily), index=df.index)
    atr_bar = pd.Series(day_key.map(atr_daily), index=df.index)

    bar_num = df.groupby(day_key).cumcount()

    mid = (df["high"] + df["low"]) / 2.0
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    close_vs_mid = (df["close"] - mid) / rng  # fracción del rango por encima del punto medio

    gap_en_atr = (prev_close_bar - df["open"]) / atr_bar  # tamaño del hueco en unidades de ATR

    out = pd.DataFrame(index=df.index)
    out["prev_close"] = prev_close_bar
    out["atr_daily_prev"] = atr_bar
    out["gap_en_atr"] = gap_en_atr
    out["midpoint"] = mid
    out["close_vs_mid_frac"] = close_vs_mid
    out["bar_num_en_dia"] = bar_num
    return out


def generate_signals(df, gap_atr, atr_period, hold_bars, midpoint_buffer):
    day_key, prev_close_daily, atr_daily = _daily_context(df, atr_period)

    prev_close_bar = pd.Series(day_key.map(prev_close_daily), index=df.index)
    atr_bar = pd.Series(day_key.map(atr_daily), index=df.index)

    bar_num = df.groupby(day_key).cumcount()
    day_size = df.groupby(day_key)["close"].transform("size")
    first_bar = bar_num == 0
    second_bar = bar_num == 1
    last_bar = bar_num == (day_size - 1)

    valid_ctx = prev_close_bar.notna() & atr_bar.notna()

    # Condición de hueco bajista evaluada en la primera barra del día
    gap_thresh = gap_atr * atr_bar
    is_gap_down = (df["open"] < (prev_close_bar - gap_thresh)) & valid_ctx

    mid = (df["high"] + df["low"]) / 2.0
    rng = df["high"] - df["low"]
    closed_strong = df["close"] > (mid + midpoint_buffer * rng)

    first_bar_signal = first_bar & is_gap_down & closed_strong

    # Se propaga la señal de la primera barra al resto de las barras del mismo día
    entry_trigger_day = first_bar_signal.groupby(day_key).any()
    entered_day = pd.Series(day_key.map(entry_trigger_day), index=df.index).fillna(False).astype(bool)

    # Entrada en la apertura de la SEGUNDA barra del día, solo si la primera disparó
    entries = (second_bar & entered_day).fillna(False)

    # --- Salidas ---
    after_entry = bar_num >= 1  # desde la barra de entrada en adelante
    gap_closed = df["close"] > prev_close_bar
    exit_bar_num = 1 + hold_bars
    scheduled_exit = bar_num == exit_bar_num

    exits = entered_day & after_entry & (scheduled_exit | gap_closed | last_bar)
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits