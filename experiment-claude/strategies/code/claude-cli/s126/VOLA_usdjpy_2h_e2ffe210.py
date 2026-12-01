import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 40, "int"),
    "pct_comp": (0.05, 0.5, "float"),
    "k": (1.0, 6.0, "float"),
    "hold_max": (10, 100, "int"),
}

_PCTL_WINDOW = 400


def indicators(df, n, pct_comp, k, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Rango de las n barras (incluye la barra actual, ya cerrada)
    range_n = high.rolling(n, min_periods=n).max() - low.rolling(n, min_periods=n).min()

    # Percentil del rango actual dentro de sus últimos _PCTL_WINDOW valores
    # (rolling.rank(pct=True) usa solo la ventana pasada+actual, sin fuga futura)
    range_percentile = range_n.rolling(_PCTL_WINDOW, min_periods=_PCTL_WINDOW).rank(pct=True)

    # Estado de compresión: rango en el percentil inferior pct_comp
    compression_state = (range_percentile <= pct_comp).astype(float)

    # Niveles de ruptura, calculados con las n barras PREVIAS (shift(1) evita usar la barra actual)
    breakout_level = high.rolling(n, min_periods=n).max().shift(1)
    canal_bajo = low.rolling(n, min_periods=n).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["range_n"] = range_n
    out["range_percentile"] = range_percentile
    out["compression_state"] = compression_state
    out["breakout_level"] = breakout_level
    out["canal_bajo"] = canal_bajo
    return out


def generate_signals(df, n, pct_comp, k, hold_max):
    ind = indicators(df, n, pct_comp, k, hold_max)

    close = df["close"]
    breakout_level = ind["breakout_level"]
    canal_bajo = ind["canal_bajo"]
    range_n = ind["range_n"]
    compression_active = ind["compression_state"] > 0.5

    cond_break = close > breakout_level
    cond_break = cond_break.fillna(False)

    cond_break_prev = cond_break.shift(1).fillna(False)
    comp_prev = compression_active.shift(1).fillna(False)

    # Primera barra que rompe el máximo de las n previas, habiendo compresión activa en la barra anterior
    entries_raw = (cond_break & (~cond_break_prev) & comp_prev).fillna(False)

    n_bars = len(df)
    entries_arr = np.zeros(n_bars, dtype=bool)
    exits_arr = np.zeros(n_bars, dtype=bool)

    close_vals = close.to_numpy()
    canal_vals = canal_bajo.to_numpy()
    range_vals = range_n.to_numpy()
    entries_raw_vals = entries_raw.to_numpy()

    in_position = False
    entry_price = np.nan
    entry_range = np.nan
    bars_held = 0

    for i in range(n_bars):
        if in_position:
            bars_held += 1
            exit_signal = False

            c = canal_vals[i]
            if not np.isnan(c) and close_vals[i] < c:
                exit_signal = True

            if not np.isnan(entry_range) and close_vals[i] >= entry_price + k * entry_range:
                exit_signal = True

            if bars_held >= hold_max:
                exit_signal = True

            if exit_signal:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_range = np.nan
                bars_held = 0
        else:
            if entries_raw_vals[i]:
                entries_arr[i] = True
                in_position = True
                entry_price = close_vals[i]
                r = range_vals[i]
                entry_range = r if not np.isnan(r) else 0.0
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits