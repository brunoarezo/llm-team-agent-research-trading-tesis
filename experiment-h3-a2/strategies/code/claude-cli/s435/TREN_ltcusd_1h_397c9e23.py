import pandas as pd
import numpy as np

PARAM_SPACE = {
    "break_bars": (5, 170, "int"),
    "range_mult": (1.0, 3.5, "float"),
    "range_len": (20, 170, "int"),
    "hold_bars": (2, 30, "int"),
    "stop_mult": (0.5, 3.5, "float"),
}


def indicators(df, break_bars, range_mult, range_len, hold_bars, stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low

    # Máximo de las break_bars barras previas (sin incluir la actual)
    prior_max_high = high.shift(1).rolling(window=break_bars, min_periods=break_bars).max()

    # Mediana de rango reciente (ventana de range_len barras, incluyendo actual)
    median_range = bar_range.rolling(window=range_len, min_periods=range_len).median()

    range_expansion_ratio = bar_range / median_range

    # Posición del cierre dentro del rango de la barra [0,1]
    denom = (high - low).replace(0, np.nan)
    close_position_in_bar = (close - low) / denom

    # ATR simple sobre range_len barras (promedio del rango, usando datos pasados y actual)
    atr = bar_range.rolling(window=range_len, min_periods=range_len).mean()

    out = pd.DataFrame(index=df.index)
    out["prior_max_high"] = prior_max_high
    out["bar_range"] = bar_range
    out["median_range"] = median_range
    out["range_expansion_ratio"] = range_expansion_ratio
    out["close_position_in_bar"] = close_position_in_bar
    out["atr"] = atr
    return out


def generate_signals(df, break_bars, range_mult, range_len, hold_bars, stop_mult):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, break_bars, range_mult, range_len, hold_bars, stop_mult)

    new_high_break = close > ind["prior_max_high"]
    range_expanded = ind["bar_range"] > (range_mult * ind["median_range"])
    close_upper_third = ind["close_position_in_bar"] >= (2.0 / 3.0)

    raw_entry_signal = (new_high_break & range_expanded & close_upper_third).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    low_vals = low.values
    atr_vals = ind["atr"].values
    raw_vals = raw_entry_signal.values

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    max_price_since_entry = np.nan

    for t in range(n):
        if in_position:
            max_price_since_entry = max(max_price_since_entry, close_vals[t])

            bars_held = t - entry_idx
            cond_time = bars_held >= hold_bars
            cond_fail = close_vals[t] < entry_low

            atr_val = atr_vals[t]
            if np.isnan(atr_val):
                cond_stop = False
            else:
                cond_stop = close_vals[t] < (max_price_since_entry - stop_mult * atr_val)

            if cond_time or cond_fail or cond_stop:
                exits[t] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
                max_price_since_entry = np.nan
        else:
            if raw_vals[t]:
                entries[t] = True
                in_position = True
                entry_idx = t
                entry_low = low_vals[t]
                max_price_since_entry = close_vals[t]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits