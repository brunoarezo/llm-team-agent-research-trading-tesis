import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_lookback": (150, 900, "int"),
    "vol_q": (0.1, 0.45, "float"),
    "exit_q": (0.55, 0.9, "float"),
    "ma_len": (50, 450, "int"),
    "hold_bars": (6, 60, "int"),
}


def indicators(df, vol_lookback, vol_q, exit_q, ma_len, hold_bars):
    close = df["close"]
    volume = df["volume"]

    # Actividad medida en ticks/volumen, suavizada en 24 barras (sin usar futuro)
    activity = volume.rolling(window=24, min_periods=24).mean()

    # Umbrales dinámicos a partir de la distribución pasada de 'activity'
    # (rolling quantile usa solo datos hasta la barra actual)
    low_threshold = activity.rolling(window=vol_lookback, min_periods=vol_lookback).quantile(vol_q)
    high_threshold = activity.rolling(window=vol_lookback, min_periods=vol_lookback).quantile(exit_q)

    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["activity"] = activity
    out["low_threshold"] = low_threshold
    out["high_threshold"] = high_threshold
    out["ma"] = ma
    out["close_above_ma"] = (close > ma).astype(float)
    out["is_illiquid"] = (activity < low_threshold).astype(float)
    out["is_liquid_again"] = (activity > high_threshold).astype(float)

    return out


def generate_signals(df, vol_lookback, vol_q, exit_q, ma_len, hold_bars):
    ind = indicators(df, vol_lookback, vol_q, exit_q, ma_len, hold_bars)

    close = df["close"]
    n = len(df)

    low_illiquid = ind["activity"] < ind["low_threshold"]
    above_ma = close > ind["ma"]
    entry_condition = (low_illiquid & above_ma).fillna(False)

    liquid_again = (ind["activity"] > ind["high_threshold"]).fillna(False)

    valid_mask = ind["activity"].notna() & ind["low_threshold"].notna() & ind["ma"].notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_bar = -1

    cond_vals = entry_condition.values
    liquid_vals = liquid_again.values
    valid_vals = valid_mask.values

    for i in range(n):
        if not in_position:
            # Entrada en la barra siguiente al cumplimiento: se evalúa la
            # condición en i-1 y se entra en i (ya usa solo info pasada).
            if i > 0 and valid_vals[i - 1] and cond_vals[i - 1]:
                entries.iloc[i] = True
                in_position = True
                entry_bar = i
        else:
            bars_held = i - entry_bar
            exit_now = False
            if valid_vals[i - 1] if i > 0 else False:
                if liquid_vals[i - 1]:
                    exit_now = True
            if bars_held >= hold_bars:
                exit_now = True
            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_bar = -1

    return entries, exits