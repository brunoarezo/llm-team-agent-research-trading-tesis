import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_break": (6, 14, "int"),
    "n_base": (5, 18, "int"),
    "hold": (14, 30, "int"),
    "w_stop": (4, 10, "int"),
}


def indicators(df, n_break, n_base, hold, w_stop):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Techo de ruptura: máximo de las n_break barras previas (sin la actual)
    breakout_ceiling = high.shift(1).rolling(window=n_break, min_periods=n_break).max()

    # Ventana reciente R = [t-n_base, t-1]
    r_low_min = low.shift(1).rolling(window=n_base, min_periods=n_base).min()
    r_high_max = high.shift(1).rolling(window=n_base, min_periods=n_base).max()

    # Ventana previa P = [t-2*n_base, t-n_base-1]
    p_low_min = low.shift(1 + n_base).rolling(window=n_base, min_periods=n_base).min()
    p_high_max = high.shift(1 + n_base).rolling(window=n_base, min_periods=n_base).max()

    # Diferencias continuas (para auditar uso de datos y fuerza de la condición)
    base_rise = r_low_min - p_low_min
    ceiling_rise = r_high_max - p_high_max
    breakout_margin = close - breakout_ceiling

    # Stop de salida: mínimo de las w_stop barras inmediatamente anteriores
    stop_level = low.shift(1).rolling(window=w_stop, min_periods=w_stop).min()

    out = pd.DataFrame(index=df.index)
    out["breakout_ceiling"] = breakout_ceiling
    out["r_low_min"] = r_low_min
    out["r_high_max"] = r_high_max
    out["p_low_min"] = p_low_min
    out["p_high_max"] = p_high_max
    out["base_rise"] = base_rise
    out["ceiling_rise"] = ceiling_rise
    out["breakout_margin"] = breakout_margin
    out["stop_level"] = stop_level
    return out


def generate_signals(df, n_break, n_base, hold, w_stop):
    close = df["close"]
    ind = indicators(df, n_break, n_base, hold, w_stop)

    cond_breakout = close > ind["breakout_ceiling"]
    cond_base_rise = ind["r_low_min"] > ind["p_low_min"]
    cond_ceiling_flat = ind["r_high_max"] <= ind["p_high_max"]

    raw_entry = cond_breakout & cond_base_rise & cond_ceiling_flat
    raw_entry = raw_entry.fillna(False)

    # No operar en la barra de medianoche (00:00 hora del broker)
    is_midnight = df.index.hour == 0
    raw_entry = raw_entry & (~is_midnight)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    stop_vals = ind["stop_level"].values
    hour_vals = df.index.hour.values

    in_position = False
    entry_idx = -1

    for t in range(n):
        if not in_position:
            if raw_entry.iloc[t]:
                entries.iloc[t] = True
                in_position = True
                entry_idx = t
        else:
            bars_since_entry = t - entry_idx
            cond_hold = bars_since_entry >= hold
            cond_stop = (not math.isnan(stop_vals[t])) and (close_vals[t] < stop_vals[t])

            if cond_hold or cond_stop:
                if hour_vals[t] == 0:
                    # Diferir cierre a la siguiente barra (04:00)
                    continue
                else:
                    exits.iloc[t] = True
                    in_position = False
                    entry_idx = -1

    # Si quedó una posición abierta sin señal de salida disparada por falta de datos
    # al final de la serie, no forzamos cierre artificial (se deja que el backtest lo maneje).

    return entries, exits