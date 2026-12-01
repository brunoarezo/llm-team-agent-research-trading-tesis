import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "drift_lookback": (30, 90, "int"),
    "trend_ma": (60, 200, "int"),
    "atr_period": (14, 45, "int"),
    "atr_calm_pct": (70.0, 90.0, "float"),
    "stop_atr_mult": (1.0, 3.5, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _rollover_mask(index):
    # Barra que contiene el rollover diario: se aproxima como la barra de 4h
    # cuyo inicio cae en la franja de menor actividad (00:00 hora del broker,
    # zona horaria del índice tal como llega el dato).
    return index.hour == 0


def indicators(df, drift_lookback, trend_ma, atr_period, atr_calm_pct, stop_atr_mult):
    close = df["close"]
    ret = close.pct_change()

    rollover = _rollover_mask(df.index)
    rollover_ret = ret.where(rollover, 0.0)

    # Deriva de arrastre acumulada: suma de los retornos de las barras de
    # rollover en la ventana de las últimas `drift_lookback` sesiones (barras
    # 4h), calculada solo con datos ya cerrados (rolling causal).
    carry_drift = rollover_ret.rolling(window=drift_lookback, min_periods=drift_lookback).sum()

    ma_trend = close.rolling(window=trend_ma, min_periods=trend_ma).mean()

    tr = _true_range(df)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    # Percentiles causales del ATR sobre una ventana de 250 barras: para cada
    # barra, posición relativa del ATR actual dentro de sus últimas 250
    # observaciones (incluida ella misma), sin mirar hacia adelante.
    atr_pct_rank = atr.rolling(window=250, min_periods=100).apply(
        lambda x: (x <= x[-1]).sum() / len(x) * 100.0, raw=True
    )

    out = pd.DataFrame(
        {
            "carry_drift": carry_drift,
            "ma_trend": ma_trend,
            "atr": atr,
            "atr_pct_rank": atr_pct_rank,
        },
        index=df.index,
    )
    return out


def generate_signals(df, drift_lookback, trend_ma, atr_period, atr_calm_pct, stop_atr_mult):
    ind = indicators(df, drift_lookback, trend_ma, atr_period, atr_calm_pct, stop_atr_mult)
    close = df["close"]

    calm_entry = ind["atr_pct_rank"] < atr_calm_pct
    calm_exit_threshold = min(atr_calm_pct + 10.0, 99.0)
    calm_exit = ind["atr_pct_rank"] > calm_exit_threshold

    entry_cond = (
        (ind["carry_drift"] > 0)
        & (close > ind["ma_trend"])
        & calm_entry
    )

    trend_broken = close < ind["ma_trend"]
    vol_disarm = calm_exit

    valid = ind[["carry_drift", "ma_trend", "atr", "atr_pct_rank"]].notna().all(axis=1)

    entries = entry_cond & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    close_vals = close.values
    atr_vals = ind["atr"].values
    entries_vals = entries.values
    trend_broken_vals = trend_broken.fillna(False).values
    vol_disarm_vals = vol_disarm.fillna(False).values

    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                entry_price = close_vals[i]
        else:
            stop_price = entry_price - stop_atr_mult * atr_vals[i] if not math.isnan(atr_vals[i]) else -np.inf
            hit_stop = close_vals[i] < stop_price if not math.isnan(stop_price) else False
            if trend_broken_vals[i] or vol_disarm_vals[i] or hit_stop:
                exits_vals[i] = True
                in_position = False
                entry_price = np.nan

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits