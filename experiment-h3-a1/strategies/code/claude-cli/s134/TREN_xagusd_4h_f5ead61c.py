import pandas as pd
import numpy as np

PARAM_SPACE = {
    "slow_ma_n": (40, 160, "int"),
    "slope_n": (5, 40, "int"),
    "don_n": (10, 60, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, slow_ma_n, slope_n, don_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    slow_ma = close.rolling(slow_ma_n, min_periods=slow_ma_n).mean()
    slow_ma_slope = slow_ma - slow_ma.shift(slope_n)

    don_upper = high.rolling(don_n, min_periods=don_n).max()
    don_lower = low.rolling(don_n, min_periods=don_n).min()
    don_mid = (don_upper + don_lower) / 2.0

    out = pd.DataFrame(
        {
            "slow_ma": slow_ma,
            "slow_ma_slope": slow_ma_slope,
            "don_upper": don_upper,
            "don_lower": don_lower,
            "don_mid": don_mid,
        },
        index=df.index,
    )
    return out


def generate_signals(df, slow_ma_n, slope_n, don_n, hold_max):
    ind = indicators(df, slow_ma_n, slope_n, don_n, hold_max)

    close = df["close"]
    prev_close = close.shift(1)
    prev_mid = ind["don_mid"].shift(1)

    slow_ma = ind["slow_ma"].values
    slope = ind["slow_ma_slope"].values
    mid = ind["don_mid"].values
    upper = ind["don_upper"].values
    lower = ind["don_lower"].values
    close_v = close.values
    prev_close_v = prev_close.values
    prev_mid_v = prev_mid.values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    upper_at_entry = np.nan

    for t in range(n):
        if not in_position:
            valid = (
                not np.isnan(slow_ma[t])
                and not np.isnan(slope[t])
                and not np.isnan(mid[t])
                and not np.isnan(prev_mid_v[t])
                and not np.isnan(lower[t])
                and not np.isnan(prev_close_v[t])
            )
            if valid:
                regime_up = (close_v[t] > slow_ma[t]) and (slope[t] > 0)
                crossed_down = (close_v[t] < mid[t]) and (prev_close_v[t] >= prev_mid_v[t])
                above_lower = close_v[t] > lower[t]
                if regime_up and crossed_down and above_lower:
                    entries.iloc[t] = True
                    in_position = True
                    bars_held = 0
                    upper_at_entry = upper[t]
                    continue
        else:
            bars_held += 1
            exit_now = False

            if not np.isnan(close_v[t]) and not np.isnan(upper_at_entry):
                if close_v[t] > upper_at_entry:
                    exit_now = True

            if not np.isnan(close_v[t]) and not np.isnan(lower[t]):
                if close_v[t] < lower[t]:
                    exit_now = True

            if bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits.iloc[t] = True
                in_position = False
                bars_held = 0
                upper_at_entry = np.nan

    return entries, exits