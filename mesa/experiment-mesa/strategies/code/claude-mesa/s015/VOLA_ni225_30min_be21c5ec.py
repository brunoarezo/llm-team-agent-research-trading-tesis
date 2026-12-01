import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_dn": (2, 12, "int"),
    "k_sig": (1.0, 2.2, "float"),
    "t_frac": (0.5, 1.5, "float"),
    "hold_mult": (1, 4, "int"),
}


def indicators(df, n_dn, k_sig, t_frac, hold_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr48 = tr.rolling(48, min_periods=48).mean()

    ret_ndn = close - close.shift(n_dn)

    thresh = -k_sig * atr48 * math.sqrt(n_dn)

    hour = df.index.hour
    is_session = ((hour >= 17) & (hour <= 22)).astype(int)

    # Rolling max of closes over the n_dn+1 bars prior to current bar
    # (i.e., closes from t-(n_dn+1) .. t-1), used to build the target level
    prior_window_max = close.shift(1).rolling(n_dn + 1, min_periods=n_dn + 1).max()

    out = pd.DataFrame(index=df.index)
    out["atr48"] = atr48
    out["ret_ndn"] = ret_ndn
    out["thresh"] = thresh
    out["is_session"] = is_session
    out["prior_window_max"] = prior_window_max
    out["trigger_dist"] = ret_ndn - thresh
    out["hold_bars"] = hold_mult * 6
    return out


def generate_signals(df, n_dn, k_sig, t_frac, hold_mult):
    close = df["close"]
    ind = indicators(df, n_dn, k_sig, t_frac, hold_mult)

    hour = df.index.hour
    is_session = (hour >= 17) & (hour <= 22)
    not_midnight = hour != 0

    entry_cond = (
        is_session
        & not_midnight
        & (ind["ret_ndn"] <= ind["thresh"])
        & ind["thresh"].notna()
        & ind["ret_ndn"].notna()
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    atr_vals = ind["atr48"].values
    prior_max_vals = ind["prior_window_max"].values
    hold_bars = int(hold_mult * 6)
    entry_cond_vals = entry_cond.values
    hour_vals = hour.values

    in_position = False
    entry_price = 0.0
    entry_idx = -1
    target_price = 0.0
    stop_price = 0.0

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entry_price = close_vals[i]
                entry_idx = i
                pm = prior_max_vals[i]
                atr = atr_vals[i]
                if not np.isnan(pm) and not np.isnan(atr):
                    target_price = entry_price + t_frac * (pm - entry_price)
                    stop_price = entry_price - 2.0 * atr
                    entries[i] = True
                    in_position = True
        else:
            price = close_vals[i]
            bars_held = i - entry_idx
            hit_target = price >= target_price
            hit_stop = price <= stop_price
            hit_budget = bars_held >= hold_bars

            if hit_target or hit_stop or hit_budget:
                if hour_vals[i] == 0:
                    # defer exit to next bar (00:30), skip closing now
                    continue
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits