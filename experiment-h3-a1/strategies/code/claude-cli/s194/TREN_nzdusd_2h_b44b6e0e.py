import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (50, 250, "int"),
    "n_corto": (5, 40, "int"),
    "atr_mult": (1.0, 6.0, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df, n_largo, n_corto, atr_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma_long = close.rolling(window=n_largo, min_periods=n_largo).mean()
    sma_short = close.rolling(window=n_corto, min_periods=n_corto).mean()

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma_long
    out["sma_short"] = sma_short
    out["atr14"] = atr14
    out["close_vs_long"] = close - sma_long
    out["close_vs_short"] = close - sma_short
    return out


def generate_signals(df, n_largo, n_corto, atr_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma_long = close.rolling(window=n_largo, min_periods=n_largo).mean()
    sma_short = close.rolling(window=n_corto, min_periods=n_corto).mean()

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    long_ok = close >= sma_long
    below_short = close < sma_short

    def consecutive_true_count(flag):
        flag = flag.fillna(False)
        reset_group = (~flag).cumsum()
        return flag.groupby(reset_group).cumsum()

    clean_streak = consecutive_true_count(long_ok)
    pullback_len = consecutive_true_count(below_short)
    pullback_len_prev = pullback_len.shift(1).fillna(0)

    cross_up_short = (close > sma_short) & (prev_close < sma_short.shift(1))

    valid = sma_long.notna() & sma_short.notna()

    raw_entry = (
        valid
        & cross_up_short
        & (pullback_len_prev > 0)
        & long_ok
        & (clean_streak >= (pullback_len_prev + 1))
    ).fillna(False)

    n = len(df)
    close_arr = close.to_numpy()
    sma_long_arr = sma_long.to_numpy()
    atr_arr = atr14.to_numpy()
    raw_entry_arr = raw_entry.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            trend_break = (not np.isnan(sma_long_arr[i])) and close_arr[i] < sma_long_arr[i]
            target_hit = (not np.isnan(entry_atr)) and close_arr[i] >= entry_price + atr_mult * entry_atr
            time_stop = bars_in_trade >= hold_max
            if trend_break or target_hit or time_stop:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0
        else:
            if raw_entry_arr[i] and not np.isnan(atr_arr[i]):
                entries[i] = True
                in_position = True
                entry_price = close_arr[i]
                entry_atr = atr_arr[i]
                bars_in_trade = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s