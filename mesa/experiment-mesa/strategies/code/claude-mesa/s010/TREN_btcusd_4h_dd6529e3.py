import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "er_min": (0.15, 0.50, "float"),
    "hold_max": (8, 40, "int"),
}

BREAKOUT_WINDOW = 30
STOP_FRACTION = 0.92


def indicators(df, er_min, hold_max):
    close = df["close"]

    # Techo de 30 barras previas (no incluye la barra actual)
    prior_max = close.shift(1).rolling(BREAKOUT_WINDOW).max()
    prior_max_prev = close.shift(2).rolling(BREAKOUT_WINDOW).max()

    # Mediana de los 30 cierres previos (para la salida)
    prior_median = close.shift(1).rolling(BREAKOUT_WINDOW).median()

    # Eficiencia de Kaufman sobre ventana de 30 barras, usando info hasta t
    net_change = (close - close.shift(BREAKOUT_WINDOW)).abs()
    path_sum = close.diff().abs().rolling(BREAKOUT_WINDOW).sum()
    er = net_change / path_sum.replace(0.0, np.nan)
    er = er.clip(upper=1.0)

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["prior_max"] = prior_max
    out["prior_max_prev"] = prior_max_prev
    out["prior_median"] = prior_median
    out["er"] = er
    out["breakout_trigger"] = (close > prior_max) & (close.shift(1) <= prior_max_prev)
    out["er_enabler"] = er >= er_min
    out["raw_signal"] = out["breakout_trigger"] & out["er_enabler"]

    return out


def generate_signals(df, er_min, hold_max):
    ind = indicators(df, er_min, hold_max)
    close = df["close"]
    n = len(df)

    raw_signal = ind["raw_signal"].fillna(False).to_numpy()
    prior_median = ind["prior_median"].to_numpy()
    close_arr = close.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for t in range(n):
        if in_position:
            bars_held = t - entry_idx
            stop_price = entry_price * STOP_FRACTION
            med = prior_median[t]

            cond_support = (not np.isnan(med)) and (close_arr[t] < med)
            cond_hold = bars_held >= hold_max
            cond_stop = close_arr[t] < stop_price

            if cond_support or cond_hold or cond_stop:
                if t + 1 < n:
                    exits[t + 1] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
            continue

        if raw_signal[t]:
            if t + 1 < n:
                entries[t + 1] = True
                in_position = True
                entry_idx = t + 1
                entry_price = close_arr[t + 1] if not np.isnan(close_arr[t + 1]) else close_arr[t]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s