import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (5, 30, "int"),
    "vol_lookback": (40, 150, "int"),
    "pct_high": (0.70, 0.95, "float"),
    "decay_bars": (3, 20, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, vol_n, vol_lookback, pct_high, decay_bars, hold_max):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    realized_vol = log_ret.rolling(window=vol_n, min_periods=vol_n).std()

    pct_threshold = realized_vol.rolling(
        window=vol_lookback, min_periods=vol_lookback
    ).quantile(pct_high)

    median_vol = realized_vol.rolling(
        window=vol_lookback, min_periods=vol_lookback
    ).median()

    was_spike = (realized_vol > pct_threshold)
    spike_in_window = was_spike.rolling(window=decay_bars, min_periods=1).max().astype(bool)

    below_median = realized_vol < median_vol
    above_high = realized_vol > pct_threshold

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_vol"] = realized_vol
    out["pct_threshold"] = pct_threshold
    out["median_vol"] = median_vol
    out["spike_in_window"] = spike_in_window
    out["below_median"] = below_median
    out["above_high"] = above_high
    return out


def generate_signals(df, vol_n, vol_lookback, pct_high, decay_bars, hold_max):
    ind = indicators(df, vol_n, vol_lookback, pct_high, decay_bars, hold_max)

    valid = ind["realized_vol"].notna() & ind["pct_threshold"].notna() & ind["median_vol"].notna()

    entries = (ind["spike_in_window"] & ind["below_median"] & valid).fillna(False)
    exit_regime_break = (ind["above_high"] & valid).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_break_arr = exit_regime_break.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_break_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)
    entries = pd.Series(entries_arr, index=df.index)

    return entries, exits