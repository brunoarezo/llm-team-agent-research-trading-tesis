import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_mom": (3, 8, "int"),
    "stop_mult": (1.0, 3.0, "float"),
    "target_mult": (2.0, 5.0, "float"),
    "hold_max": (20, 40, "int"),
}


def indicators(df, n_mom, stop_mult, target_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    mom = close - close.shift(n_mom)

    rng = high - low
    atr0 = rng.rolling(window=20, min_periods=20).mean()

    out = pd.DataFrame(index=df.index)
    out["mom"] = mom
    out["atr0"] = atr0
    out["stop_level"] = close - stop_mult * atr0
    out["target_level"] = close + target_mult * atr0
    return out


def generate_signals(df, n_mom, stop_mult, target_mult, hold_max):
    close = df["close"]
    n = len(df)

    ind = indicators(df, n_mom, stop_mult, target_mult, hold_max)
    atr0 = ind["atr0"]
    mom = ind["mom"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    mom_valid = mom.notna().to_numpy()
    mom_pos = (mom > 0).to_numpy()
    atr0_vals = atr0.to_numpy()
    atr0_valid = atr0.notna().to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr0 = np.nan
    entry_idx = -1

    for t in range(n):
        if not in_position:
            if mom_valid[t] and mom_pos[t] and atr0_valid[t]:
                entries_arr[t] = True
                in_position = True
                entry_price = close_vals[t]
                entry_atr0 = atr0_vals[t]
                entry_idx = t
        else:
            u = t
            price_u = close_vals[u]
            hit_stop = price_u <= entry_price - stop_mult * entry_atr0
            hit_target = price_u >= entry_price + target_mult * entry_atr0
            bars_held = u - entry_idx
            hit_time = bars_held >= hold_max

            if hit_stop or hit_target or hit_time:
                exits_arr[u] = True
                in_position = False
                entry_price = np.nan
                entry_atr0 = np.nan
                entry_idx = -1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits