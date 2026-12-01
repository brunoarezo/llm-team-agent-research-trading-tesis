import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (10, 200, "int"),
    "max_drawdown_pct": (0.01, 0.15, "float"),
    "hold_bars": (2, 30, "int"),
    "hora_corte": (0, 23, "int"),
}


def indicators(df, trend_n, max_drawdown_pct, hold_bars, hora_corte):
    close = df["close"]
    high = df["high"]

    # Media móvil larga: define la estructura alcista que justifica cobrar el carry.
    trend_ma = close.rolling(window=trend_n, min_periods=trend_n).mean()

    # Máximo móvil (solo pasado) para medir el retroceso desde el reciente máximo.
    rolling_max = high.rolling(window=trend_n, min_periods=trend_n).max()
    drawdown_pct = (rolling_max - close) / rolling_max

    # Barra que contiene el corte de financiación diario (hora_corte) o la barra
    # inmediatamente anterior: ambas son ventanas válidas para entrar y quedar
    # posicionado antes de que se aplique el devengo.
    hour = pd.Series(df.index.hour, index=df.index)
    cutoff_bucket = (hora_corte // 4) * 4
    preceding_bucket = (cutoff_bucket - 4) % 24
    is_cutoff_bar = hour.isin([cutoff_bucket, preceding_bucket]).astype(float)

    out = pd.DataFrame(
        {
            "trend_ma": trend_ma,
            "rolling_max": rolling_max,
            "drawdown_pct": drawdown_pct,
            "is_cutoff_bar": is_cutoff_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_n, max_drawdown_pct, hold_bars, hora_corte):
    ind = indicators(df, trend_n, max_drawdown_pct, hold_bars, hora_corte)
    close = df["close"]

    structure_ok = close > ind["trend_ma"]
    shallow_pullback = ind["drawdown_pct"] < max_drawdown_pct
    cutoff_bar = ind["is_cutoff_bar"] > 0.5

    raw_entries = (cutoff_bar & structure_ok & shallow_pullback).fillna(False)
    structure_break = (close <= ind["trend_ma"]).fillna(False)

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    raw_entries_vals = raw_entries.values
    structure_break_vals = structure_break.values

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if structure_break_vals[i] or bars_held >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

        if (not in_position) and raw_entries_vals[i]:
            entries_arr[i] = True
            in_position = True
            bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits