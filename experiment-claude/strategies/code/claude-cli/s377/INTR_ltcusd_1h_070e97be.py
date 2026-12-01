import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "pct_liq": (0.10, 0.40, "float"),
    "min_hist_hours": (168, 720, "int"),
    "hold_bars": (3, 24, "int"),
    "tp_atr": (0.5, 3.0, "float"),
    "atr_period": (7, 21, "int"),
}


def _tick_volume_proxy(df):
    # proxy de actividad de tics: volumen de la barra (no hay columna de tics)
    return df["volume"]


def _expanding_hourly_liquidity_rank(df, min_hist_hours):
    # Para cada barra, calcula el percentil (dentro de la hora del día) del
    # volumen medio esperado para esa hora, usando SOLO historia pasada
    # (expanding, sin look-ahead). Antes de acumular min_hist_hours barras
    # de historia, no hay suficiente información y se devuelve NaN.
    vol = _tick_volume_proxy(df)
    hours = df.index.hour

    hourly_mean = pd.Series(index=df.index, dtype=float)

    # acumuladores por hora del día (0-23): suma y conteo, actualizados barra a barra
    sums = np.zeros(24)
    counts = np.zeros(24)

    out = np.full(len(df), np.nan)
    vol_vals = vol.values
    n = len(df)

    for i in range(n):
        h = hours[i]
        if i >= min_hist_hours and counts[h] > 0:
            out[i] = sums[h] / counts[h]
        # actualizar acumuladores con la barra actual (pasa a estar disponible
        # para barras futuras, nunca para la actual)
        sums[h] += vol_vals[i]
        counts[h] += 1

    hourly_mean = pd.Series(out, index=df.index)
    return hourly_mean


def indicators(df, pct_liq, min_hist_hours, hold_bars, tp_atr, atr_period):
    pct_liq = float(pct_liq)
    min_hist_hours = int(min_hist_hours)
    hold_bars = int(hold_bars)
    tp_atr = float(tp_atr)
    atr_period = int(atr_period)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    # volumen medio histórico por hora del día (expanding, sin look-ahead)
    hourly_mean_vol = _expanding_hourly_liquidity_rank(df, min_hist_hours)

    # umbral dinámico: percentil pct_liq de la distribución de medias horarias
    # vistas hasta el momento (expanding quantile), para no usar info futura
    liquidity_threshold = hourly_mean_vol.expanding(min_periods=2).quantile(pct_liq)

    is_illiquid_hour = hourly_mean_vol < liquidity_threshold

    # retorno de la barra previa cerrada (sin shift negativo)
    prev_bar_return = close.pct_change(1)

    # ATR(14)-like, calculado solo con datos pasados
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    out = pd.DataFrame(index=df.index)
    out["hourly_mean_vol"] = hourly_mean_vol
    out["liquidity_threshold"] = liquidity_threshold
    out["is_illiquid_hour"] = is_illiquid_hour.astype(float)
    out["prev_bar_return"] = prev_bar_return
    out["atr"] = atr
    return out


def generate_signals(df, pct_liq, min_hist_hours, hold_bars, tp_atr, atr_period):
    pct_liq = float(pct_liq)
    min_hist_hours = int(min_hist_hours)
    hold_bars = int(hold_bars)
    tp_atr = float(tp_atr)
    atr_period = int(atr_period)

    ind = indicators(df, pct_liq, min_hist_hours, hold_bars, tp_atr, atr_period)

    close = df["close"]
    n = len(df)

    is_illiquid = ind["is_illiquid_hour"].fillna(0).astype(bool).values
    prev_ret = ind["prev_bar_return"].values
    atr_vals = ind["atr"].values
    close_vals = close.values

    valid = (
        ~np.isnan(ind["hourly_mean_vol"].values)
        & ~np.isnan(ind["liquidity_threshold"].values)
        & ~np.isnan(prev_ret)
        & ~np.isnan(atr_vals)
    )

    entry_cond = is_illiquid & (prev_ret < 0) & valid

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            if entry_cond[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
        else:
            bars_held = i - entry_idx
            cum_return = (close_vals[i] - entry_price) / entry_price if entry_price != 0 else 0.0
            tp_level = tp_atr * (entry_atr / entry_price) if entry_price != 0 and not np.isnan(entry_atr) else np.inf

            hit_tp = cum_return >= tp_level
            hit_time = bars_held >= hold_bars

            if hit_tp or hit_time:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits