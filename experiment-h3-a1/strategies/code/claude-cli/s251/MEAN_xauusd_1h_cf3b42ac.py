import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 30, "int"),
    "recover_pct": (0.4, 0.9, "float"),
    "range_mult": (0.7, 2.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, lookback, recover_pct, range_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_high = high.shift(1)
    prev_low = low.shift(1)

    # Mínimo de las 'lookback' barras anteriores, excluyendo la barra actual
    low_n = prev_low.rolling(window=lookback, min_periods=lookback).min()

    bar_range = high - low
    pos = (close - low) / bar_range.replace(0, np.nan)

    # True range clásico para medir el tamaño de la barra de ejecución
    tr = pd.concat(
        [
            (high - low),
            (high - prev_high.combine(prev_low, min)).abs(),
            (low - prev_high.combine(prev_low, max)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    tr = tr.fillna(bar_range)
    atr = tr.rolling(window=lookback, min_periods=lookback).mean()

    sweep = (low < low_n).astype(float)
    reclaim = (pos >= recover_pct).astype(float)
    range_ok = (bar_range >= range_mult * atr).astype(float)

    out = pd.DataFrame(
        {
            "low_n": low_n,
            "bar_range": bar_range,
            "pos": pos,
            "atr": atr,
            "sweep": sweep,
            "reclaim": reclaim,
            "range_ok": range_ok,
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback, recover_pct, range_mult, hold_max):
    ind = indicators(df, lookback, recover_pct, range_mult, hold_max)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    valid = ind["low_n"].notna() & ind["atr"].notna() & ind["bar_range"].gt(0)

    sweep = low < ind["low_n"]
    reclaim = ind["pos"] >= recover_pct
    range_ok = ind["bar_range"] >= (range_mult * ind["atr"])

    entries = valid & sweep & reclaim & range_ok
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()

    in_position = False
    entry_pos = -1
    entry_high = np.nan
    entry_low = np.nan

    entry_set = set(entry_idx.tolist())

    for i in range(n):
        if not in_position:
            if i in entry_set:
                in_position = True
                entry_pos = i
                entry_high = high_arr[i]
                entry_low = low_arr[i]
        else:
            bars_held = i - entry_pos
            hit_target = close_arr[i] > entry_high
            hit_stop = close_arr[i] < entry_low
            hit_time = bars_held >= hold_max

            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_pos = -1
                entry_high = np.nan
                entry_low = np.nan
                # Evitar reentrada en la misma barra de salida
                if i in entry_set:
                    entries.iloc[i] = False

    return entries, exits