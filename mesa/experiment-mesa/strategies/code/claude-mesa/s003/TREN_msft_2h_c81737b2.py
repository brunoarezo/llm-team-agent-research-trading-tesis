import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_mom": (6, 40, "int"),
    "stop_atr": (1.0, 6.0, "float"),
    "hold_max": (15, 80, "int"),
}

def indicators(df, n_mom, stop_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    mom_short = close - close.shift(n_mom)
    mom_long = close - close.shift(2 * n_mom)

    bar_range = (high - low)
    atr0 = bar_range.rolling(window=20, min_periods=20).mean()

    out = pd.DataFrame(index=df.index)
    out["mom_short"] = mom_short
    out["mom_long"] = mom_long
    out["atr0"] = atr0
    return out

def generate_signals(df, n_mom, stop_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    n = len(df)

    ind = indicators(df, n_mom, stop_atr, hold_max)
    mom_short = ind["mom_short"]
    mom_long = ind["mom_long"]
    atr0 = ind["atr0"]

    close_vals = close.values
    mom_short_vals = mom_short.values
    mom_long_vals = mom_long.values
    atr0_vals = atr0.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr0 = np.nan
    entry_idx = -1

    min_start = 2 * n_mom  # need enough history for mom_long and mom_short

    for t in range(n):
        if not in_position:
            if t < min_start:
                continue
            if np.isnan(mom_short_vals[t]) or np.isnan(mom_long_vals[t]):
                continue
            if np.isnan(atr0_vals[t]):
                continue
            cond_short = mom_short_vals[t] > 0
            cond_long = mom_long_vals[t] > 0
            if cond_short and cond_long:
                entries[t] = True
                in_position = True
                entry_price = close_vals[t]
                entry_atr0 = atr0_vals[t]
                entry_idx = t
        else:
            # Evaluate exit conditions at bar t (t > entry_idx), on close
            if t <= entry_idx:
                continue

            # (a) stop condition
            stop_hit = close_vals[t] <= (entry_price - stop_atr * entry_atr0)

            # (b) confirmed turn: two consecutive bars v = t-1 and v = t with mom_short < 0
            turn_hit = False
            if t - 1 > entry_idx - 1 and (t - 1) >= n_mom:
                v1 = t - 1
                v2 = t
                if v1 >= n_mom and v2 >= n_mom:
                    m1 = mom_short_vals[v1]
                    m2 = mom_short_vals[v2]
                    if not (np.isnan(m1) or np.isnan(m2)):
                        turn_hit = (m1 < 0) and (m2 < 0)

            # (c) max holding period
            hold_hit = (t - entry_idx) >= hold_max

            if stop_hit or turn_hit or hold_hit:
                exits[t] = True
                in_position = False
                entry_price = np.nan
                entry_atr0 = np.nan
                entry_idx = -1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s