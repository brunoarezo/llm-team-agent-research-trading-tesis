import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (30, 150, "int"),
    "atr_n": (5, 30, "int"),
    "vol_win": (20, 120, "int"),
    "vol_mult": (0.5, 1.2, "float"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, ma_long, atr_n, vol_win, vol_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_long = close.rolling(ma_long, min_periods=ma_long).mean()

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
    atr_median = atr.rolling(vol_win, min_periods=vol_win).median()
    atr_threshold = vol_mult * atr_median

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma_long
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["atr_threshold"] = atr_threshold
    out["close_above_sma"] = close > sma_long
    out["range_contracted"] = atr < atr_threshold
    out["close_rising"] = close > prev_close
    return out


def generate_signals(df, ma_long, atr_n, vol_win, vol_mult, hold_bars):
    ind = indicators(df, ma_long, atr_n, vol_win, vol_mult, hold_bars)
    close = df["close"]

    valid = (
        ind["sma_long"].notna()
        & ind["atr"].notna()
        & ind["atr_threshold"].notna()
    )

    entries = (
        ind["close_above_sma"]
        & ind["range_contracted"]
        & ind["close_rising"]
        & valid
    ).fillna(False)

    cross_below_sma = (close < ind["sma_long"]) & valid
    cross_below_sma = cross_below_sma.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    cross_arr = cross_below_sma.to_numpy()

    for i in entry_idx:
        time_exit = i + hold_bars
        trend_exit = None
        end = min(n, time_exit + 1)
        for j in range(i + 1, end):
            if cross_arr[j]:
                trend_exit = j
                break
        if trend_exit is not None:
            exit_i = trend_exit
        else:
            exit_i = time_exit
        if exit_i < n:
            exits.iloc[exit_i] = True

    return entries, exits