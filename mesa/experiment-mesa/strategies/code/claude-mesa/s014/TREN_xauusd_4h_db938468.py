import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (20, 90, "int"),
    "p": (2, 8, "int"),
    "p_out": (1, 5, "int"),
}


def _nth_highest(window, p):
    # p-esimo valor mas alto: p=1 -> maximo
    if len(window) < p:
        return np.nan
    sorted_vals = np.sort(window)[::-1]
    return sorted_vals[p - 1]


def _nth_lowest(window, p_out):
    # p_out-esimo valor mas bajo: p_out=1 -> minimo
    if len(window) < p_out:
        return np.nan
    sorted_vals = np.sort(window)
    return sorted_vals[p_out - 1]


def indicators(df, n, p, p_out):
    close = df["close"]

    n_out = int(round(n / 2))
    if n_out < 1:
        n_out = 1

    # Umbral de entrada: p-esimo cierre mas alto de las n barras
    # inmediatamente anteriores (ventana desplazada, no incluye la barra actual).
    upper_level = (
        close.shift(1)
        .rolling(window=n, min_periods=n)
        .apply(lambda w: _nth_highest(w, p), raw=True)
    )

    # Umbral de salida: p_out-esimo cierre mas bajo de las n_out barras
    # inmediatamente anteriores.
    lower_level = (
        close.shift(1)
        .rolling(window=n_out, min_periods=n_out)
        .apply(lambda w: _nth_lowest(w, p_out), raw=True)
    )

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["upper_level"] = upper_level
    out["lower_level"] = lower_level
    out["n_out"] = n_out
    return out


def generate_signals(df, n, p, p_out):
    close = df["close"]
    ind = indicators(df, n, p, p_out)

    upper_level = ind["upper_level"]
    lower_level = ind["lower_level"]

    cycle_budget = 6 * n

    is_midnight = df.index.hour == 0

    raw_entry_cond = (close > upper_level) & upper_level.notna()
    raw_exit_cond = (close < lower_level) & lower_level.notna()

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    pending_exit = False  # salida diferida por caer en barra de 00:00

    for i in range(n_bars):
        if not in_position:
            if raw_entry_cond.iloc[i] and not is_midnight[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                pending_exit = False
        else:
            bars_held = i - entry_idx
            cycle_expired = bars_held >= cycle_budget
            exit_signal = raw_exit_cond.iloc[i] or pending_exit or cycle_expired

            if exit_signal:
                if is_midnight[i]:
                    # diferir la salida al cierre de la barra siguiente
                    pending_exit = True
                else:
                    exits.iloc[i] = True
                    in_position = False
                    entry_idx = -1
                    pending_exit = False

    return entries, exits