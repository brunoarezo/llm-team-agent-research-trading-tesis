import numpy as np
import pandas as pd

PARAM_SPACE = {
    "w": (3, 12, "int"),
    "q": (0.3, 0.7, "float"),
    "h": (2, 9, "int"),
    "tgt": (0.3, 2.0, "float"),
}


def indicators(df, w, q, h, tgt):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Rango de la ventana previa (w barras ANTERIORES a la actual, sin mirar la barra en curso)
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    window_max_high = prev_high.rolling(window=w, min_periods=w).max()
    window_min_low = prev_low.rolling(window=w, min_periods=w).min()
    window_range = window_max_high - window_min_low

    bar_range = high - low

    # Ratio recorrido_de_la_barra / rango_de_la_ventana (continuo, evita division por cero)
    safe_window_range = window_range.replace(0.0, np.nan)
    breakout_ratio = bar_range / safe_window_range

    # Posicion relativa del cierre dentro del propio rango de la barra (continuo)
    safe_bar_range = bar_range.replace(0.0, np.nan)
    close_pos_in_bar = (close - low) / safe_bar_range

    out = pd.DataFrame(index=df.index)
    out["window_max_high"] = window_max_high
    out["window_min_low"] = window_min_low
    out["window_range"] = window_range
    out["bar_range"] = bar_range
    out["breakout_ratio"] = breakout_ratio
    out["close_pos_in_bar"] = close_pos_in_bar
    return out


def generate_signals(df, w, q, h, tgt):
    ind = indicators(df, w, q, h, tgt)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    window_max_high = ind["window_max_high"]
    window_range = ind["window_range"]
    bar_range = ind["bar_range"]

    hours = df.index.hour
    not_midnight = hours != 0

    cond1 = close > window_max_high
    cond2 = bar_range >= (q * window_range)
    cond3 = close >= (low + (2.0 / 3.0) * bar_range)

    entry_signal = (cond1 & cond2 & cond3 & not_midnight).fillna(False).to_numpy()

    n = len(df)
    close_arr = close.to_numpy(copy=True)
    bar_range_arr = bar_range.to_numpy(copy=True)
    hours_arr = hours.to_numpy(copy=True)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    pending_exit = False
    entry_price = 0.0
    entry_range = 0.0
    bars_held = 0
    h_cap = min(int(h), 9)

    for i in range(n):
        if in_position:
            bars_held += 1

            if pending_exit:
                exits[i] = True
                in_position = False
                pending_exit = False
                bars_held = 0
                entry_price = 0.0
                entry_range = 0.0
                continue

            target_price = entry_price + tgt * entry_range
            cond_a = close_arr[i] >= target_price
            cond_b = bars_held >= h_cap

            if cond_a or cond_b:
                if hours_arr[i] == 0:
                    pending_exit = True
                else:
                    exits[i] = True
                    in_position = False
                    bars_held = 0
                    entry_price = 0.0
                    entry_range = 0.0
            continue

        if entry_signal[i]:
            entries[i] = True
            in_position = True
            entry_price = close_arr[i]
            entry_range = bar_range_arr[i]
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits