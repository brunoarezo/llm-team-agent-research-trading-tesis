import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (3, 15, "int"),        # barras de retroceso para medir la caida acumulada
    "d_min": (0.5, 4.0, "float"),  # caida minima exigida, en multiplos de ATR
    "n": (5, 30, "int"),        # periodo del ATR y de la media movil de salida
    "hold_max": (5, 60, "int"), # barras maximas en posicion antes de forzar salida
}


def indicators(df, k, d_min, n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n, min_periods=n).mean()

    close_shift_k = close.shift(k)
    d = (close - close_shift_k) / atr

    bar_range = (high - low).replace(0, np.nan)
    stab_ratio = (close - low) / bar_range

    sma_close = close.rolling(window=n, min_periods=n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["d"] = d
    out["stab_ratio"] = stab_ratio
    out["sma_close"] = sma_close
    return out


def generate_signals(df, k, d_min, n, hold_max):
    ind = indicators(df, k, d_min, n, hold_max)

    d = ind["d"].to_numpy()
    stab_ratio = ind["stab_ratio"].to_numpy()
    sma = ind["sma_close"].to_numpy()
    close = df["close"].to_numpy()

    raw_entry = (d <= -d_min) & (stab_ratio > 0.5)

    n_bars = len(df)
    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n_bars):
        if in_position:
            bars_in_position += 1
            sma_i = sma[i]
            mean_exit = (not np.isnan(sma_i)) and (close[i] > sma_i)
            time_exit = bars_in_position >= hold_max
            if mean_exit or time_exit:
                exits[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_in_position = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s