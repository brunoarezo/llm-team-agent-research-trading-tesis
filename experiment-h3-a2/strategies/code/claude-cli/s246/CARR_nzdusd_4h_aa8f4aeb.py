import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_slow": (30, 120, "int"),
    "n_fast": (5, 25, "int"),
    "k_dev": (0.5, 3.0, "float"),
    "slope_lookback_frac": (0.3, 0.7, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_slow, n_fast, k_dev, slope_lookback_frac, hold_max):
    close = df["close"]

    sma_slow = close.rolling(n_slow).mean()
    sma_fast = close.rolling(n_fast).mean()

    slope_lb = max(1, int(round(n_slow * slope_lookback_frac)))
    sma_slow_prev = sma_slow.shift(slope_lb)
    slow_slope = sma_slow - sma_slow_prev

    returns_fast = close.pct_change()
    dev_fast = returns_fast.rolling(n_fast).std()

    deviation = (close - sma_fast) / (dev_fast * close)

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["sma_fast"] = sma_fast
    out["slow_slope"] = slow_slope
    out["dev_fast"] = dev_fast
    out["deviation"] = deviation
    return out


def generate_signals(df, n_slow, n_fast, k_dev, slope_lookback_frac, hold_max):
    close = df["close"]
    ind = indicators(df, n_slow, n_fast, k_dev, slope_lookback_frac, hold_max)

    sma_slow = ind["sma_slow"]
    sma_fast = ind["sma_fast"]
    slow_slope = ind["slow_slope"]
    deviation = ind["deviation"]

    structure_up = (close > sma_slow) & (slow_slope > 0)
    weakness = deviation <= -k_dev

    valid = sma_slow.notna() & sma_fast.notna() & deviation.notna() & slow_slope.notna()

    entries_raw = structure_up & weakness & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    sma_fast_vals = sma_fast.values
    sma_slow_vals = sma_slow.values
    entries_raw_vals = entries_raw.values
    valid_vals = valid.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            exit_signal = False

            if valid_vals[i]:
                if close_vals[i] > sma_fast_vals[i]:
                    exit_signal = True
                elif close_vals[i] < sma_slow_vals[i]:
                    exit_signal = True

            if bars_in_trade >= hold_max:
                exit_signal = True

            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits