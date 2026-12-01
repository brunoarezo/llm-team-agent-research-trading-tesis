import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (20, 120, "int"),
    "hold_bars": (6, 24, "int"),
    "stop_atr": (1.0, 4.0, "float"),
    "atr_n": (10, 30, "int"),
    "hora_cierre": (20, 23, "int"),
}


def indicators(df, sma_n, hold_bars, stop_atr, atr_n, hora_cierre):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    is_close_bar = df.index.hour == hora_cierre
    trend_up = close > sma

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["trend_up"] = trend_up.astype(float)
    out["is_close_bar"] = is_close_bar.astype(float)
    return out


def generate_signals(df, sma_n, hold_bars, stop_atr, atr_n, hora_cierre):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    is_close_bar = df.index.hour == hora_cierre
    trend_up = close > sma

    raw_entry = is_close_bar & trend_up & sma.notna() & atr.notna()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    low_vals = low.to_numpy()
    atr_vals = atr.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            stopped_out = low_vals[i] <= stop_price
            time_out = bars_held >= hold_bars
            if stopped_out or time_out:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                stop_price = np.nan
                continue

        if (not in_position) and raw_entry_vals[i]:
            entries[i] = True
            in_position = True
            entry_idx = i
            entry_price = close_vals[i]
            stop_price = entry_price - stop_atr * atr_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits