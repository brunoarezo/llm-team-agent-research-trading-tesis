import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (20, 250, "int"),
    "caida_sigmas": (1.0, 4.0, "float"),
    "tick_mult": (1.0, 4.0, "float"),
    "hold_bars": (2, 40, "int"),
}


def indicators(df, vol_window, caida_sigmas, tick_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()

    sigma = ret.rolling(vol_window).std().shift(1)

    vol_ma = volume.rolling(vol_window).mean().shift(1)
    tick_ratio = volume / vol_ma

    bar_range = high - low
    close_pos = (close - low)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sigma"] = sigma
    out["tick_ratio"] = tick_ratio
    out["bar_range"] = bar_range
    out["close_pos"] = close_pos
    out["threshold"] = -caida_sigmas * sigma
    return out


def generate_signals(df, vol_window, caida_sigmas, tick_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()
    sigma = ret.rolling(vol_window).std().shift(1)
    vol_ma = volume.rolling(vol_window).mean().shift(1)
    tick_ratio = volume / vol_ma
    bar_range = high - low

    caida_extrema = ret <= (-caida_sigmas * sigma)
    tics_altos = tick_ratio >= tick_mult
    cierre_bajo = (close - low) <= (0.33 * bar_range)

    valid = sigma.notna() & vol_ma.notna() & (bar_range > 0)

    entries = caida_extrema & tics_altos & cierre_bajo & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    high_vals = high.to_numpy()
    close_vals = close.to_numpy()

    last_exit_covered = -1
    for i in entry_idx:
        if i <= last_exit_covered:
            # ya hay una salida pendiente que cubre este tramo, pero
            # permitimos nuevas entradas igualmente; solo evitamos
            # recalcular salidas duplicadas sin sentido
            pass
        entry_high = high_vals[i]
        exit_i = None
        max_j = min(n - 1, i + hold_bars)
        for j in range(i + 1, max_j + 1):
            if close_vals[j] > entry_high:
                exit_i = j
                break
        if exit_i is None:
            exit_i = max_j
        exits.iloc[exit_i] = True
        last_exit_covered = exit_i

    return entries, exits