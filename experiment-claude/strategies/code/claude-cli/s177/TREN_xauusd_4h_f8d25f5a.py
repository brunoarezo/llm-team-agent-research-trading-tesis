import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lenta": (30, 120, "int"),
    "n_rapida": (5, 30, "int"),
    "slope_lag": (2, 20, "int"),
    "atr_n": (5, 30, "int"),
    "k_atr": (1.0, 4.0, "float"),
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, n_lenta, n_rapida, slope_lag, atr_n, k_atr):
    close = df["close"]

    sma_slow = close.rolling(n_lenta).mean()
    sma_fast = close.rolling(n_rapida).mean()
    slope = sma_slow - sma_slow.shift(slope_lag)
    tr = _true_range(df)
    atr = tr.rolling(atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["sma_fast"] = sma_fast
    out["slope_lenta"] = slope
    out["atr"] = atr
    out["dist_a_sma_fast"] = close - sma_fast
    return out


def generate_signals(df, n_lenta, n_rapida, slope_lag, atr_n, k_atr):
    close = df["close"]

    sma_slow = close.rolling(n_lenta).mean()
    sma_fast = close.rolling(n_rapida).mean()
    slope_up = sma_slow > sma_slow.shift(slope_lag)
    slope_off = sma_slow <= sma_slow.shift(slope_lag)

    tr = _true_range(df)
    atr = tr.rolling(atr_n).mean()

    above_fast = close > sma_fast
    above_fast_prev = above_fast.shift(1).fillna(False)
    cross_up_fast = above_fast & (~above_fast_prev)

    trend_ok = (close > sma_slow) & slope_up
    raw_entry = (trend_ok & cross_up_fast).fillna(False)
    slope_off = slope_off.fillna(False)

    n = len(df)
    close_vals = close.to_numpy()
    sma_fast_vals = sma_fast.to_numpy()
    slope_off_vals = slope_off.to_numpy()
    atr_vals = atr.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                in_position = True
                entry_price = close_vals[i]
                entries[i] = True
        else:
            base_exit = close_vals[i] < sma_fast_vals[i]
            slope_exit = bool(slope_off_vals[i])
            vol_stop = False
            if not np.isnan(atr_vals[i]):
                vol_stop = close_vals[i] < (entry_price - k_atr * atr_vals[i])

            if base_exit or slope_exit or vol_stop:
                exits[i] = True
                in_position = False
                entry_price = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits