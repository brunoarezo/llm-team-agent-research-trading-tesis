import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_breakout": (5, 40, "int"),
    "m_exit": (5, 40, "int"),
    "atr_period": (5, 30, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_breakout, m_exit, atr_period, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(atr_period, min_periods=atr_period).mean()
    atr_prev_n = atr.shift(n_breakout)

    # Máximo de las N barras previas, excluyendo la barra actual (breakout de referencia)
    rolling_high_n = high.rolling(n_breakout, min_periods=n_breakout).max().shift(1)

    # Mínimo de las M barras previas, excluyendo la barra actual (Donchian de salida)
    rolling_low_m = low.rolling(m_exit, min_periods=m_exit).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["atr_prev_n"] = atr_prev_n
    out["rolling_high_n"] = rolling_high_n
    out["rolling_low_m"] = rolling_low_m
    return out


def generate_signals(df, n_breakout, m_exit, atr_period, hold_max):
    ind = indicators(df, n_breakout, m_exit, atr_period, hold_max)

    close = df["close"]

    raw_entry_cond = (close > ind["rolling_high_n"]) & (ind["atr"] > ind["atr_prev_n"])
    raw_exit_donchian = close < ind["rolling_low_m"]

    # Copias explícitas a arrays de numpy nuevos (evita arrays de solo lectura
    # derivados de vistas internas de pandas al asignar por índice más abajo).
    entry_cond_arr = np.asarray(raw_entry_cond.fillna(False), dtype=bool).copy()
    exit_donchian_arr = np.asarray(raw_exit_donchian.fillna(False), dtype=bool).copy()

    n = len(df)
    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if exit_donchian_arr[i] or bars_since_entry >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_since_entry = 0
        else:
            if entry_cond_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_since_entry = 0

    entries = pd.Series(entries_out, index=df.index, dtype=bool)
    exits = pd.Series(exits_out, index=df.index, dtype=bool)

    return entries, exits