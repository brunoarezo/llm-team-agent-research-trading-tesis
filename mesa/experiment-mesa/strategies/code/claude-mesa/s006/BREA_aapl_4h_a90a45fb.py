import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_break": (4, 21, "int"),
    "buf": (0.0, 0.007, "float"),
    "w_long": (20, 110, "int"),
    "hold_max": (12, 36, "int"),
    "w_exit": (5, 12, "int"),
}


def indicators(df, k_break, buf, w_long, hold_max, w_exit):
    close = df["close"]
    high = df["high"]

    # H(t): maximo de high entre t-k_break y t-1, usando solo barras cerradas previas
    rolling_high_prev = high.shift(1).rolling(window=k_break, min_periods=k_break).max()
    breakout_level = rolling_high_prev * (1.0 + buf)

    # close(t-k_break) y close(t-k_break-w_long): debilidad previa a la ventana de ruptura
    close_at_window_start = close.shift(k_break)
    close_before_window = close.shift(k_break + w_long)

    # media movil de cierres para la salida
    exit_ma = close.rolling(window=w_exit, min_periods=w_exit).mean()

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["rolling_high_prev"] = rolling_high_prev
    out["breakout_level"] = breakout_level
    out["close_at_window_start"] = close_at_window_start
    out["close_before_window"] = close_before_window
    out["exit_ma"] = exit_ma
    return out


def generate_signals(df, k_break, buf, w_long, hold_max, w_exit):
    ind = indicators(df, k_break, buf, w_long, hold_max, w_exit)

    close = ind["close"]
    breakout_level = ind["breakout_level"]
    close_at_window_start = ind["close_at_window_start"]
    close_before_window = ind["close_before_window"]
    exit_ma = ind["exit_ma"]

    # Condicion (1): ruptura con penetracion
    cond_breakout = close > breakout_level

    # Condicion (2): debilidad previa medida enteramente antes de la ventana de ruptura
    cond_weak = close_at_window_start < close_before_window

    valid = breakout_level.notna() & close_before_window.notna()

    cond_c = cond_breakout & cond_weak & valid
    cond_c = cond_c.fillna(False)

    cond_c_prev = cond_c.shift(1).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if cond_c.iloc[i] and not cond_c_prev.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_since_entry = i - entry_idx
            exit_signal = False

            ma_val = exit_ma.iloc[i]
            if pd.notna(ma_val) and close.iloc[i] < ma_val:
                exit_signal = True

            if bars_since_entry >= hold_max:
                exit_signal = True

            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits