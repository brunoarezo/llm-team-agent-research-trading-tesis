import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_window": (5, 40, "int"),
    "high_pct": (60.0, 95.0, "float"),
    "contract_lag": (1, 8, "int"),
    "hold_max": (4, 60, "int"),
}

_RANK_WINDOW = 300


def indicators(df, vol_window, high_pct, contract_lag, hold_max):
    close = df["close"]
    ret = close.pct_change()

    realized_vol = ret.rolling(vol_window).std()

    pct_rank = realized_vol.rolling(_RANK_WINDOW).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )
    median_vol = realized_vol.rolling(_RANK_WINDOW).median()

    vol_lagged = realized_vol.shift(contract_lag)
    contracting = realized_vol < vol_lagged

    close_up = close > close.shift(1)

    was_extreme_recent = (pct_rank >= high_pct).rolling(6).max().fillna(0).astype(bool)

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_pct_rank"] = pct_rank
    out["median_vol"] = median_vol
    out["vol_lagged"] = vol_lagged
    out["contracting"] = contracting
    out["close_up"] = close_up
    out["was_extreme_recent"] = was_extreme_recent

    return out


def generate_signals(df, vol_window, high_pct, contract_lag, hold_max):
    ind = indicators(df, vol_window, high_pct, contract_lag, hold_max)

    entries = (
        ind["was_extreme_recent"]
        & ind["contracting"]
        & ind["close_up"]
    ).fillna(False)

    vol_below_median = (ind["realized_vol"] < ind["median_vol"]).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_cond_arr = vol_below_median.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_cond_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i] and not exits_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits