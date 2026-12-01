import pandas as pd
import numpy as np
import math

# ---------------------------------------------------------------------------
# Estrategia: Prima de la barra de reapertura semanal en XAGUSD 1h
#
# Cada semana el mercado spot cierra el viernes y reabre el domingo por la
# tarde. Esa reapertura es la única discontinuidad estructural de liquidez
# del calendario semanal: el libro está vacío, los stops acumulados durante
# el cierre se ejecutan sin contraparte real y el precio suele abrir con un
# hueco bajista mecánico. Compramos el cierre de esa barra de reapertura
# cuando el hueco es material (medido en ATR de la semana previa) y la
# propia barra ya no amplía la caída (cierra por encima de su apertura).
# Salimos cuando se cumplen N barras de espera o cuando el hueco se cierra
# (el precio recupera el cierre de la última barra de la semana previa).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "k_gap": (0.1, 2.0, "float"),
    "atr_n": (5, 40, "int"),
    "hold_bars": (2, 24, "int"),
    "gap_threshold_hours": (20.0, 60.0, "float"),
}


def _week_context(df, atr_n, gap_threshold_hours):
    """Construye, sin usar información futura, las series de contexto:
    - is_new_week: barra de reapertura semanal (primer barra tras el hueco de fin de semana)
    - close_prev_week: close de la última barra de la semana previa, fijado en la barra de
      reapertura y propagado (ffill) durante toda la semana actual
    - atr_prev: ATR de atr_n barras calculado con datos cerrados hasta la última barra de la
      semana previa (no incluye la barra de reapertura), fijado y propagado igual que arriba
    - week_id: identificador incremental de semana (para contar barras desde la reapertura)
    """
    atr_n = int(atr_n)

    idx = df.index.to_series()
    gap_hours = idx.diff().dt.total_seconds() / 3600.0
    is_new_week = (gap_hours > gap_threshold_hours).fillna(False)

    week_id = is_new_week.cumsum()

    prev_close = df["close"].shift(1)

    high_low = df["high"] - df["low"]
    high_pc = (df["high"] - prev_close).abs()
    low_pc = (df["low"] - prev_close).abs()
    tr = pd.concat([high_low, high_pc, low_pc], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # En la barra de reapertura: prev_close es el close de la última barra de la semana previa,
    # y atr.shift(1) es el ATR calculado con barras ya cerradas hasta esa misma última barra.
    close_prev_week = prev_close.where(is_new_week).ffill()
    atr_prev = atr.shift(1).where(is_new_week).ffill()

    bars_since_week_start = df.groupby(week_id).cumcount()

    return is_new_week, close_prev_week, atr_prev, week_id, bars_since_week_start, gap_hours


def indicators(df, k_gap, atr_n, hold_bars, gap_threshold_hours):
    is_new_week, close_prev_week, atr_prev, week_id, bars_since_week_start, gap_hours = _week_context(
        df, atr_n, gap_threshold_hours
    )

    gap_size = close_prev_week - df["open"]
    gap_threshold_value = k_gap * atr_prev

    out = pd.DataFrame(index=df.index)
    out["gap_hours"] = gap_hours
    out["is_new_week"] = is_new_week.astype(float)
    out["week_id"] = week_id.astype(float)
    out["bars_since_week_start"] = bars_since_week_start.astype(float)
    out["close_prev_week"] = close_prev_week
    out["atr_prev"] = atr_prev
    out["gap_size"] = gap_size
    out["gap_threshold_value"] = gap_threshold_value
    return out


def generate_signals(df, k_gap, atr_n, hold_bars, gap_threshold_hours):
    hold_bars = int(hold_bars)

    is_new_week, close_prev_week, atr_prev, week_id, bars_since_week_start, gap_hours = _week_context(
        df, atr_n, gap_threshold_hours
    )

    have_context = close_prev_week.notna() & atr_prev.notna()

    # (a) hueco bajista material respecto al cierre de la última barra de la semana previa
    gap_material = df["open"] < (close_prev_week - k_gap * atr_prev)
    # (b) la barra de reapertura ya no amplía el hueco: cierra igual o por encima de su apertura
    bar_holds = df["close"] >= df["open"]

    entries = is_new_week & have_context & gap_material & bar_holds
    entries = entries.fillna(False)

    # Salidas: N barras desde la reapertura de la semana, o antes si el hueco se cierra
    # (close vuelve a superar el close de la última barra de la semana previa).
    exit_hold = bars_since_week_start >= hold_bars
    exit_gap_closed = have_context & (df["close"] >= close_prev_week)

    exits = (exit_hold | exit_gap_closed) & (~is_new_week)
    exits = exits.fillna(False)

    return entries, exits