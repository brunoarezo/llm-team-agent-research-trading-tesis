import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "inicio_rango": (0, 5, "int"),
    "fin_rango": (4, 11, "int"),
    "margen_ruptura": (0.0, 0.5, "float"),
    "mult_objetivo": (0.25, 2.5, "float"),
    "max_rango": (0.5, 2.0, "float"),
}


def _compute_components(df, inicio_rango, fin_rango, margen_ruptura, mult_objetivo, max_rango):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    idx = df.index

    hour = pd.Series(idx.hour, index=idx)
    # clave de día, sin depender de freq del índice (evita NullFrequencyError)
    date_key = pd.Series(idx.floor("D"), index=idx)

    is_asian = (hour >= inicio_rango) & (hour < fin_rango)

    high_masked = high.where(is_asian)
    low_masked = low.where(is_asian)

    # máximo/mínimo acumulado dentro de la ventana asiática, congelado luego
    # (causal: solo usa barras ya cerradas, nunca información futura)
    cummax = high_masked.groupby(date_key).cummax()
    cummin = low_masked.groupby(date_key).cummin()

    asian_high = cummax.groupby(date_key).ffill()
    asian_low = cummin.groupby(date_key).ffill()
    asian_range = asian_high - asian_low

    # valor diario congelado (uno por día) y mediana de los últimos 20 días
    # anteriores (shift(1) posicional, sin freq -> no dispara NullFrequencyError)
    daily_range = asian_range.groupby(date_key).last()
    daily_median = daily_range.rolling(20, min_periods=5).median().shift(1)

    median_rango = date_key.map(daily_median)

    threshold_high = asian_high + margen_ruptura * asian_range
    target = asian_high + mult_objetivo * asian_range
    range_ok = asian_range < (max_rango * median_rango)

    after_session = hour >= fin_rango

    return {
        "hour": hour,
        "date_key": date_key,
        "is_asian": is_asian,
        "after_session": after_session,
        "asian_high": asian_high,
        "asian_low": asian_low,
        "asian_range": asian_range,
        "median_rango": median_rango,
        "threshold_high": threshold_high,
        "target": target,
        "close": close,
    }


def indicators(df, inicio_rango, fin_rango, margen_ruptura, mult_objetivo, max_rango):
    c = _compute_components(df, inicio_rango, fin_rango, margen_ruptura, mult_objetivo, max_rango)
    out = pd.DataFrame(index=df.index)
    out["asian_high"] = c["asian_high"]
    out["asian_low"] = c["asian_low"]
    out["asian_range"] = c["asian_range"]
    out["median_rango"] = c["median_rango"]
    out["threshold_high"] = c["threshold_high"]
    out["target"] = c["target"]
    return out


def generate_signals(df, inicio_rango, fin_rango, margen_ruptura, mult_objetivo, max_rango):
    c = _compute_components(df, inicio_rango, fin_rango, margen_ruptura, mult_objetivo, max_rango)

    close = c["close"]
    hour = c["hour"]
    date_key = c["date_key"]
    after_session = c["after_session"]
    asian_range = c["asian_range"]
    median_rango = c["median_rango"]
    threshold_high = c["threshold_high"]
    target = c["target"]

    valid = asian_range.notna() & median_rango.notna() & (asian_range > 0)

    raw_entry = (
        after_session
        & (close > threshold_high)
        & (asian_range < (max_rango * median_rango))
        & valid
    )
    raw_entry = raw_entry.fillna(False)

    entry_cum = raw_entry.groupby(date_key).cumsum()
    entries = raw_entry & (entry_cum == 1)

    in_position = entries.groupby(date_key).cumsum() >= 1

    target_hit = (in_position & (close >= target)).fillna(False)
    target_cum = target_hit.groupby(date_key).cumsum()
    exit_by_target = target_hit & (target_cum == 1)

    exit_target_running = exit_by_target.groupby(date_key).cumsum()
    closed_already = (exit_target_running.groupby(date_key).shift(1).fillna(0) > 0)

    is_last_bar = hour == 23
    exit_by_time = in_position & is_last_bar & (~closed_already) & (~exit_by_target)

    exits = (exit_by_target | exit_by_time).fillna(False)

    entries = entries.fillna(False).astype(bool)
    exits = exits.astype(bool)

    return entries, exits