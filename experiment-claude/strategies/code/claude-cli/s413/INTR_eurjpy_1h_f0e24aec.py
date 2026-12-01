import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_vol": (6, 60, "int"),
    "pct_vol": (30, 90, "float"),
    "n_mom": (2, 20, "int"),
    "hold_bars": (2, 12, "int"),
    "tp_bps": (10, 100, "float"),
}


def indicators(df, n_vol, pct_vol, n_mom, hold_bars, tp_bps):
    close = df["close"]

    ret = close.pct_change()

    realized_vol = ret.rolling(window=n_vol, min_periods=n_vol).std()

    vol_pctile = realized_vol.rolling(window=500, min_periods=n_vol).apply(
        lambda x: (x < x.iloc[-1]).sum() / len(x) * 100.0, raw=False
    )

    mom = close.pct_change(periods=n_mom)

    hour = df.index.hour
    is_window_hour = pd.Series(hour == 3, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["realized_vol"] = realized_vol
    out["vol_pctile"] = vol_pctile
    out["mom"] = mom
    out["is_window_hour"] = is_window_hour
    return out


def generate_signals(df, n_vol, pct_vol, n_mom, hold_bars, tp_bps):
    ind = indicators(df, n_vol, pct_vol, n_mom, hold_bars, tp_bps)
    close = df["close"]
    n = len(df)

    vol_ok = ind["vol_pctile"] <= pct_vol
    mom_ok = ind["mom"] < 0
    window_ok = ind["is_window_hour"]

    raw_entry = (window_ok & vol_ok & mom_ok).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
        else:
            bars_held = i - entry_idx
            current_price = close_vals[i]
            pnl_bps = (current_price / entry_price - 1.0) * 10000.0

            hit_tp = pnl_bps >= tp_bps
            hit_hold = bars_held >= hold_bars

            if hit_tp or hit_hold:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan

    return entries, exits