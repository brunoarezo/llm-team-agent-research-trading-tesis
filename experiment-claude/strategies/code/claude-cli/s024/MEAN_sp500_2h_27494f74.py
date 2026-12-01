import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (4, 20, "int"),
    "pct_bajo": (0.05, 0.35, "float"),
    "atr_mult": (0.5, 3.0, "float"),
    "n_salida": (5, 30, "int"),
    "hold_bars": (3, 25, "int"),
}


def indicators(df, n_rango, pct_bajo, atr_mult, n_salida, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    range_low = low.rolling(n_rango).min()
    range_high = high.rolling(n_rango).max()
    denom = (range_high - range_low).replace(0, np.nan)
    R = (close - range_low) / denom

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(20, min_periods=20).mean()

    sma_exit = close.rolling(n_salida).mean()

    out = pd.DataFrame(
        {
            "R": R,
            "range_high": range_high,
            "range_low": range_low,
            "true_range": true_range,
            "atr": atr,
            "sma_exit": sma_exit,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_rango, pct_bajo, atr_mult, n_salida, hold_bars):
    ind = indicators(df, n_rango, pct_bajo, atr_mult, n_salida, hold_bars)
    close = df["close"]
    sma_exit = ind["sma_exit"]

    entry_cond = (ind["R"] < pct_bajo) & (ind["true_range"] > atr_mult * ind["atr"])
    entry_cond = entry_cond.fillna(False)

    cross_up = (close > sma_exit) & (close.shift(1) <= sma_exit.shift(1))
    cross_up = cross_up.fillna(False)

    n = len(df)
    # Arrays propios (recién creados), nunca vistas de solo lectura de otro objeto.
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    entry_cond_vals = entry_cond.to_numpy(copy=True)
    cross_up_vals = cross_up.to_numpy(copy=True)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                in_position = True
                entry_idx = i
                entries_arr[i] = True
        else:
            bars_held = i - entry_idx
            if cross_up_vals[i] or bars_held >= hold_bars:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits