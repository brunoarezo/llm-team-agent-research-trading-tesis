import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "mult_r": (1.0, 3.0, "float"),
    "n_lb": (3, 20, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_atr, mult_r, n_lb, hold_max):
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

    atr = tr.shift(1).rolling(window=n_atr, min_periods=n_atr).mean()

    bar_range = high - low
    range_threshold = mult_r * atr

    close_prev = close.shift(1)
    is_bearish = close < close_prev

    midpoint = low + 0.5 * bar_range
    closes_upper_half = close > midpoint

    prior_low_min = low.shift(1).rolling(window=n_lb, min_periods=n_lb).min()
    is_local_extreme = low < prior_low_min

    capitulation = (
        (bar_range > range_threshold)
        & is_bearish
        & closes_upper_half
        & is_local_extreme
    )

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["range_threshold"] = range_threshold
    out["midpoint"] = midpoint
    out["prior_low_min"] = prior_low_min
    out["is_bearish"] = is_bearish
    out["closes_upper_half"] = closes_upper_half
    out["is_local_extreme"] = is_local_extreme
    out["capitulation"] = capitulation
    return out


def generate_signals(df, n_atr, mult_r, n_lb, hold_max):
    ind = indicators(df, n_atr, mult_r, n_lb, hold_max)
    capitulation = ind["capitulation"].fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    cap = capitulation.to_numpy()

    in_position = False
    signal_high = np.nan
    signal_low = np.nan
    bars_held = 0
    entry_idx = -1

    for i in range(n):
        if not in_position:
            # Entrada en la apertura de la barra siguiente a la señal (barra i-1 fue señal)
            if i > 0 and cap[i - 1]:
                entries.iloc[i] = True
                in_position = True
                signal_high = high[i - 1]
                signal_low = low[i - 1]
                bars_held = 0
                entry_idx = i
        else:
            if i > entry_idx:
                bars_held += 1
                hit_target = close[i] > signal_high
                hit_stop = close[i] < signal_low
                hit_time = bars_held >= hold_max
                if hit_target or hit_stop or hit_time:
                    exits.iloc[i] = True
                    in_position = False
                    signal_high = np.nan
                    signal_low = np.nan
                    bars_held = 0
                    entry_idx = -1

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits