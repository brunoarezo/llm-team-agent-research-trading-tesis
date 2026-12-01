import pandas as pd
import numpy as np

PARAM_SPACE = {
    "tic_n": (3, 20, "int"),
    "pct_low": (10.0, 40.0, "float"),
    "ma_n": (10, 60, "int"),
    "dev_mult": (0.5, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, tic_n, pct_low, ma_n, dev_mult, hold_max):
    close = df["close"]
    volume = df["volume"]

    lookback = max(ma_n * 3, 100)

    tick_avg = volume.rolling(tic_n).mean()
    tick_pct_rank = tick_avg.rolling(lookback).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    ma = close.rolling(ma_n).mean()
    returns = close.pct_change()
    ret_std = returns.rolling(ma_n).std()

    dist = close - ma
    dist_in_std = dist / (ret_std * close)

    out = pd.DataFrame(index=df.index)
    out["tick_avg"] = tick_avg
    out["tick_pct_rank"] = tick_pct_rank
    out["ma"] = ma
    out["ret_std"] = ret_std
    out["dist_in_std"] = dist_in_std

    return out


def generate_signals(df, tic_n, pct_low, ma_n, dev_mult, hold_max):
    ind = indicators(df, tic_n, pct_low, ma_n, dev_mult, hold_max)

    close = df["close"]
    ma = ind["ma"]

    dry_flow = ind["tick_pct_rank"] < pct_low
    stretched_below = ind["dist_in_std"] < -dev_mult

    raw_entry = dry_flow & stretched_below & ma.notna() & ind["tick_pct_rank"].notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_vals = raw_entry.values
    close_vals = close.values
    ma_vals = ma.values
    n = len(df)

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_cond = False
            if not np.isnan(ma_vals[i]) and close_vals[i] > ma_vals[i]:
                exit_cond = True
            elif bars_held >= hold_max:
                exit_cond = True

            if exit_cond:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    return entries, exits