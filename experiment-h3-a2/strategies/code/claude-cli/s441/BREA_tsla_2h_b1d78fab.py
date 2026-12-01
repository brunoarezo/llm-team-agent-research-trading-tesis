import pandas as pd
import numpy as np

PARAM_SPACE = {
    "contraction_lookback": (6, 20, "int"),
    "participation_mult": (1.0, 1.5, "float"),
    "stop_frac": (0.5, 1.5, "float"),
    "exit_bars": (4, 12, "int"),
}


def indicators(df, contraction_lookback, participation_mult, stop_frac, exit_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    bar_range = high - low

    # Rolling min of the range over the last `contraction_lookback` CLOSED bars
    # (shifted by 1 so the current bar is never part of its own contraction window).
    range_min = bar_range.shift(1).rolling(
        window=contraction_lookback, min_periods=contraction_lookback
    ).min()

    is_narrowest = bar_range.shift(1) <= range_min + 1e-12

    # Identify, for each bar, the high/range of the most recent narrowest bar B
    # seen so far (using only past, closed bars).
    narrowest_flag = is_narrowest.astype(float)
    candidate_high = high.shift(1).where(is_narrowest)
    candidate_range = bar_range.shift(1).where(is_narrowest)

    ref_high = candidate_high.ffill()
    ref_range = candidate_range.ffill()

    # Volume participation: current closed bar's volume vs median of last 20 closed bars.
    median_vol_20 = volume.shift(1).rolling(window=20, min_periods=20).median()
    vol_ratio = volume / median_vol_20

    stop_level = ref_high - stop_frac * ref_range

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["range_min_lookback"] = range_min
    out["is_narrowest_bar"] = narrowest_flag
    out["ref_high"] = ref_high
    out["ref_range"] = ref_range
    out["median_vol_20"] = median_vol_20
    out["vol_ratio"] = vol_ratio
    out["stop_level"] = stop_level
    return out


def generate_signals(df, contraction_lookback, participation_mult, stop_frac, exit_bars):
    close = df["close"]
    ind = indicators(df, contraction_lookback, participation_mult, stop_frac, exit_bars)

    ref_high = ind["ref_high"]
    vol_ratio = ind["vol_ratio"]
    stop_level = ind["stop_level"]

    valid_ref = ref_high.notna() & ind["median_vol_20"].notna()

    breakout = (close > ref_high) & (vol_ratio >= participation_mult) & valid_ref

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    current_stop = np.nan

    close_vals = close.values
    breakout_vals = breakout.values
    stop_vals = stop_level.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            stop_hit = close_vals[i] < current_stop
            time_hit = bars_in_trade >= exit_bars
            if stop_hit or time_hit:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                current_stop = np.nan
        else:
            if breakout_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
                current_stop = stop_vals[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits