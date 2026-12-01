import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_exp": (1.0, 3.0, "float"),
    "close_frac": (0.15, 0.45, "float"),
    "exit_frac": (0.3, 0.7, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, atr_n, k_exp, close_frac, exit_frac, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR calculado únicamente con barras anteriores a la actual:
    # se excluye el TR de la barra en curso del propio promedio.
    atr = tr.rolling(atr_n).mean().shift(1)

    bar_range = high - low
    expansion_ratio = bar_range / atr

    lower_third_level = low + close_frac * bar_range
    mid_level = low + exit_frac * bar_range

    out = pd.DataFrame(
        {
            "atr": atr,
            "bar_range": bar_range,
            "expansion_ratio": expansion_ratio,
            "lower_third_level": lower_third_level,
            "mid_level": mid_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, k_exp, close_frac, exit_frac, hold_max):
    ind = indicators(df, atr_n, k_exp, close_frac, exit_frac, hold_max)

    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = ind["bar_range"]
    atr = ind["atr"]
    lower_third_level = ind["lower_third_level"]

    # Señal detectada al cierre de la barra i (solo usa datos hasta i).
    raw_signal = (
        (bar_range > k_exp * atr)
        & (close < lower_third_level)
        & (close < open_)
    ).fillna(False)

    # Se ejecuta en la apertura de la barra siguiente.
    entry_trigger = raw_signal.shift(1).fillna(False)

    n = len(df)
    close_vals = close.values
    low_vals = low.values
    high_vals = high.values
    trigger_vals = entry_trigger.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_pos = False
    target_level = 0.0
    bars_held = 0

    for i in range(n):
        if in_pos:
            bars_held += 1
            cond_price = close_vals[i] > target_level
            cond_hold = bars_held >= hold_max
            if cond_price or cond_hold:
                exits_arr[i] = True
                in_pos = False
        else:
            if trigger_vals[i] and i > 0:
                entries_arr[i] = True
                in_pos = True
                sig_idx = i - 1
                target_level = low_vals[sig_idx] + exit_frac * (
                    high_vals[sig_idx] - low_vals[sig_idx]
                )
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits