import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "drop_atr": (0.1, 1.5, "float"),
    "tick_mult": (1.1, 3.0, "float"),
    "target_atr": (0.3, 3.0, "float"),
    "hold_max": (2, 40, "int"),
}


def indicators(df, atr_period, drop_atr, tick_mult, target_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    atr_prev = atr.shift(1)

    bar_range = high - low
    # posición del cierre dentro del rango de la propia barra (0 = low, 1 = high)
    close_pos_in_range = (close - low) / bar_range.replace(0, np.nan)

    close_change_atr = (close - prev_close) / atr_prev.replace(0, np.nan)

    vol_avg20 = volume.rolling(20, min_periods=20).mean()
    vol_avg20_prev = vol_avg20.shift(1)
    vol_ratio = volume / vol_avg20_prev.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["close_pos_in_range"] = close_pos_in_range
    out["close_change_atr"] = close_change_atr
    out["vol_ratio"] = vol_ratio

    return out


def generate_signals(df, atr_period, drop_atr, tick_mult, target_atr, hold_max):
    ind = indicators(df, atr_period, drop_atr, tick_mult, target_atr, hold_max)
    close = df["close"]

    cond_low_close = ind["close_pos_in_range"] <= 0.15
    cond_drop = ind["close_change_atr"] <= -drop_atr
    cond_tick_expansion = ind["vol_ratio"] >= tick_mult

    entries = (cond_low_close & cond_drop & cond_tick_expansion).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    atr_vals = ind["atr"].to_numpy()
    close_vals = close.to_numpy()

    in_pos = False
    pos_end_idx = -1

    entry_set_idx = 0
    entry_positions = entry_idx.tolist()

    for i in range(n):
        if not in_pos:
            if entries.iat[i]:
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                if np.isnan(entry_atr):
                    continue
                target_price = entry_price + target_atr * entry_atr
                in_pos = True
                bars_held = 0
                j = i
        else:
            bars_held += 1
            hit_target = close_vals[i] >= target_price
            hit_time = bars_held >= hold_max
            if hit_target or hit_time:
                exits.iat[i] = True
                in_pos = False

    return entries, exits