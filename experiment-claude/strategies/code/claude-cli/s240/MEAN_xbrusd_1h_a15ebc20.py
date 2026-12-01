import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 40, "int"),
    "penetracion_k": (0.05, 1.5, "float"),
    "ma_largo": (20, 200, "int"),
    "stop_k": (0.5, 4.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df, lookback, penetracion_k, ma_largo, stop_k, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    atr_n = 14
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # mínimo/máximo de las `lookback` barras estrictamente anteriores a t
    low_n = low.shift(1).rolling(lookback, min_periods=lookback).min()
    high_n = high.shift(1).rolling(lookback, min_periods=lookback).max()

    sma_largo = close.rolling(ma_largo, min_periods=ma_largo).mean()

    penetration = low_n - low
    bar_range = (high - low).replace(0.0, np.nan)
    close_frac = (close - low) / bar_range

    out = pd.DataFrame(
        {
            "low_n": low_n,
            "high_n": high_n,
            "atr": atr,
            "sma_largo": sma_largo,
            "penetration": penetration,
            "close_frac": close_frac,
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback, penetracion_k, ma_largo, stop_k, hold_max):
    ind = indicators(df, lookback, penetracion_k, ma_largo, stop_k, hold_max)

    n = len(df)
    close = df["close"].to_numpy(copy=True)
    low = df["low"].to_numpy(copy=True)
    high = df["high"].to_numpy(copy=True)

    low_n = ind["low_n"].to_numpy(copy=True)
    high_n = ind["high_n"].to_numpy(copy=True)
    atr = ind["atr"].to_numpy(copy=True)
    sma_largo = ind["sma_largo"].to_numpy(copy=True)
    close_frac = ind["close_frac"].to_numpy(copy=True)

    cierre_frac_min = 0.5  # absorción: cierre en la mitad superior del rango

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    target_high = np.nan

    for t in range(n):
        row_ready = (
            np.isfinite(low_n[t])
            and np.isfinite(high_n[t])
            and np.isfinite(atr[t])
            and np.isfinite(sma_largo[t])
            and np.isfinite(close_frac[t])
        )

        if in_position:
            if not np.isfinite(atr[entry_idx]):
                continue
            bars_held = t - entry_idx
            stop_level = entry_low - stop_k * atr[entry_idx]

            cond_target = close[t] > target_high
            cond_stop = close[t] < stop_level
            cond_time = bars_held >= hold_max

            if cond_target or cond_stop or cond_time:
                exits[t] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
                target_high = np.nan
            continue

        if not row_ready or t < 1 or not np.isfinite(atr[t - 1]):
            continue

        cond_sweep = low[t] < low_n[t]
        cond_recover = close[t] > low_n[t]
        cond_material = (low_n[t] - low[t]) > penetracion_k * atr[t - 1]
        cond_absorption = close_frac[t] > cierre_frac_min
        cond_structure = close[t] > sma_largo[t]

        if cond_sweep and cond_recover and cond_material and cond_absorption and cond_structure:
            entries[t] = True
            in_position = True
            entry_idx = t
            entry_low = low[t]
            target_high = high_n[t]

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)