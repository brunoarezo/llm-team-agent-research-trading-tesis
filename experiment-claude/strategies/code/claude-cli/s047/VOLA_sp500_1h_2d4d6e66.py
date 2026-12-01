import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "pan_k": (0.8, 2.5, "float"),
    "conf_r": (0.3, 0.9, "float"),
    "hold_bars": (2, 20, "int"),
    "stop_atr_mult": (0.1, 1.5, "float"),
}


def indicators(df, atr_n, pan_k, conf_r, hold_bars, stop_atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    bar_range = high - low
    ret = (close - open_) / open_

    # Condiciones de la barra de pánico (evaluadas en cada barra, luego se
    # desplazan una posición para representar t-1 respecto a la barra actual t)
    panic_ret_cond = ret < (-pan_k * atr / close)
    panic_range_cond = bar_range > (pan_k * atr)
    is_panic = (panic_ret_cond & panic_range_cond).astype(float)

    # Valores continuos de referencia (sin desplazar) para inspección
    range_ratio = bar_range / bar_range.shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["ret"] = ret
    out["panic_ret_threshold"] = -pan_k * atr / close
    out["panic_range_threshold"] = pan_k * atr
    out["is_panic_bar"] = is_panic
    out["range_ratio_vs_prev"] = range_ratio
    out["conf_r_threshold"] = conf_r
    out["stop_level"] = low.shift(1) - stop_atr_mult * atr.shift(1)
    return out


def generate_signals(df, atr_n, pan_k, conf_r, hold_bars, stop_atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    n = len(df)

    ind = indicators(df, atr_n, pan_k, conf_r, hold_bars, stop_atr_mult)
    atr = ind["atr"]
    bar_range = ind["bar_range"]
    ret = ind["ret"]

    panic_ret_cond = ret < (-pan_k * atr / close)
    panic_range_cond = bar_range > (pan_k * atr)
    is_panic = panic_ret_cond & panic_range_cond

    # Barra de pánico es t-1 respecto a la barra de confirmación t
    is_panic_prev = is_panic.shift(1).fillna(False).astype(bool)
    range_prev = bar_range.shift(1)
    high_prev = high.shift(1)
    low_prev = low.shift(1)

    contraction_cond = bar_range < (conf_r * range_prev)
    close_above_low_prev = close >= low_prev

    entries = (is_panic_prev & contraction_cond & close_above_low_prev).fillna(False)
    entries = entries.astype(bool)
    entries.iloc[0] = False

    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.values)
    close_vals = close.values
    high_vals = high.values
    low_vals = low.values
    atr_vals = atr.values
    high_prev_vals = high_prev.values

    for i in entry_idx:
        # Techo de referencia = máximo(high de t-1, high de t)
        ceiling = max(high_prev_vals[i], high_vals[i])
        stop_level = low_prev_vals_i = low.values[i - 1] - stop_atr_mult * atr_vals[i - 1] if i - 1 >= 0 else -np.inf

        exit_j = None
        max_j = min(i + hold_bars, n - 1)
        for j in range(i + 1, max_j + 1):
            if close_vals[j] > ceiling:
                exit_j = j
                break
            if close_vals[j] < stop_level:
                exit_j = j
                break
        if exit_j is None:
            exit_j = max_j
        if exit_j > i:
            exits.iloc[exit_j] = True

    return entries, exits