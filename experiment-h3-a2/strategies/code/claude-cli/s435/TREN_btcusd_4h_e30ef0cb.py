import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_len": (10, 250, "int"),
    "fast_len": (3, 40, "int"),
    "band_pct": (0.003, 0.08, "float"),
    "exit_confirm": (1, 6, "int"),
}


def indicators(df, ma_len, fast_len, band_pct, exit_confirm):
    close = df["close"]

    ma = close.rolling(ma_len, min_periods=ma_len).mean()
    fast_ma = close.rolling(fast_len, min_periods=fast_len).mean()

    upper_band = ma * (1.0 + band_pct)
    lower_band = ma * (1.0 - band_pct)

    below_fast = (close < fast_ma).astype(int)
    below_fast_streak = below_fast.groupby(
        (below_fast != below_fast.shift()).cumsum()
    ).cumsum()
    below_fast_streak = below_fast_streak.where(below_fast == 1, 0)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["fast_ma"] = fast_ma
    out["upper_band"] = upper_band
    out["lower_band"] = lower_band
    out["close_vs_upper"] = close - upper_band
    out["close_vs_lower"] = close - lower_band
    out["below_fast_streak"] = below_fast_streak

    return out


def generate_signals(df, ma_len, fast_len, band_pct, exit_confirm):
    close = df["close"]
    ind = indicators(df, ma_len, fast_len, band_pct, exit_confirm)

    upper_band = ind["upper_band"]
    lower_band = ind["lower_band"]
    below_fast_streak = ind["below_fast_streak"]

    valid = upper_band.notna() & lower_band.notna() & ind["fast_ma"].notna()

    above_upper = (close > upper_band) & valid
    below_lower = (close < lower_band) & valid
    fast_exit_trigger = (below_fast_streak >= exit_confirm) & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    # tracks whether we are allowed to enter: must have seen close go back
    # above the upper band since the last exit (or from the very start).
    armed = True

    above_upper_vals = above_upper.values
    below_lower_vals = below_lower.values
    fast_trigger_vals = fast_exit_trigger.values
    valid_vals = valid.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            continue

        if not in_position:
            if armed and above_upper_vals[i]:
                entries_arr[i] = True
                in_position = True
                armed = False
        else:
            if below_lower_vals[i] or fast_trigger_vals[i]:
                exits_arr[i] = True
                in_position = False
            # re-arm only once price goes back above the upper band
            if not armed and above_upper_vals[i]:
                armed = True

    # If not in position and not yet armed (e.g. right after an exit that
    # also coincides with a fresh above-upper bar handled above), keep as is.

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits