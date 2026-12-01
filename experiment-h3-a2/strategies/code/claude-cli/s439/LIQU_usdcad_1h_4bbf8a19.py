import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_caida": (0.5, 2.5, "float"),
    "tick_mult": (1.1, 3.0, "float"),
    "vol_n": (10, 120, "int"),
    "tp_atr": (0.3, 1.2, "float"),
    "max_barras": (2, 10, "int"),
}


def indicators(df, z_caida, tick_mult, vol_n, tp_atr, max_barras):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr_n = 14
    atr = tr.ewm(alpha=1.0 / atr_n, min_periods=atr_n, adjust=False).mean()

    bar_move = close - open_
    bar_move_abs = bar_move.abs()

    vol_avg = volume.rolling(window=vol_n, min_periods=vol_n).mean().shift(1)

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_move"] = bar_move
    out["bar_move_abs"] = bar_move_abs
    out["caida_umbral"] = z_caida * atr
    out["vol_avg"] = vol_avg
    out["tick_umbral"] = tick_mult * vol_avg
    out["close_pos"] = close_pos
    return out


def generate_signals(df, z_caida, tick_mult, vol_n, tp_atr, max_barras):
    ind = indicators(df, z_caida, tick_mult, vol_n, tp_atr, max_barras)

    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    atr = ind["atr"]
    bar_move = ind["bar_move"]
    bar_move_abs = ind["bar_move_abs"]
    vol_avg = ind["vol_avg"]
    close_pos = ind["close_pos"]

    caida_fuerte = (bar_move < 0) & (bar_move_abs > (z_caida * atr))
    volumen_alto = volume > (tick_mult * vol_avg)
    cierre_inferior = close_pos < (1.0 / 3.0)

    valid = atr.notna() & vol_avg.notna() & close_pos.notna()

    entries = caida_fuerte & volumen_alto & cierre_inferior & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    atr_arr = atr.to_numpy()

    last_exit_covered = -1

    for i in entry_idx:
        if i <= last_exit_covered:
            continue
        entry_price = close_arr[i]
        entry_atr = atr_arr[i]
        if np.isnan(entry_atr):
            continue
        tp_level = entry_price + tp_atr * entry_atr
        sl_level = entry_price - 1.5 * tp_atr * entry_atr

        exit_i = None
        last_possible = min(i + max_barras, n - 1)
        for j in range(i + 1, last_possible + 1):
            if high_arr[j] >= tp_level or low_arr[j] <= sl_level:
                exit_i = j
                break
        if exit_i is None:
            exit_i = last_possible

        if exit_i == i:
            continue

        exits.iloc[exit_i] = True
        last_exit_covered = exit_i

    return entries, exits