import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "exp_k": (1.2, 3.0, "float"),
    "trend_ma": (20, 100, "int"),
    "hold_bars": (2, 15, "int"),
    "upper_frac": (0.4, 0.8, "float"),
}


def indicators(df, atr_n, exp_k, trend_ma, hold_bars, upper_frac):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr_avg = true_range.rolling(window=atr_n, min_periods=atr_n).mean()

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    trend_ma_series = close.rolling(window=trend_ma, min_periods=trend_ma).mean()

    range_expansion_ratio = true_range / atr_avg

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr_avg"] = atr_avg
    out["range_expansion_ratio"] = range_expansion_ratio
    out["close_position"] = close_position
    out["trend_ma"] = trend_ma_series
    out["above_trend"] = close > trend_ma_series
    return out


def generate_signals(df, atr_n, exp_k, trend_ma, hold_bars, upper_frac):
    ind = indicators(df, atr_n, exp_k, trend_ma, hold_bars, upper_frac)

    expansion_ok = ind["range_expansion_ratio"] > exp_k
    rejection_ok = ind["close_position"] > upper_frac
    trend_ok = ind["above_trend"]

    entries = expansion_ok & rejection_ok & trend_ok
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    high = df["high"]
    close = df["close"]

    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        signal_high = high.iloc[i]
        time_exit_i = i + hold_bars
        exit_pos = None

        breakout_limit = min(time_exit_i, n - 1)
        for j in range(i + 1, breakout_limit + 1):
            if close.iloc[j] > signal_high:
                exit_pos = j
                break

        if exit_pos is None:
            exit_pos = time_exit_i if time_exit_i < n else n - 1

        if exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits