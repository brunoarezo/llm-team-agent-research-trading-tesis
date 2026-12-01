import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ref": (10, 50, "int"),
    "exp_mult": (1.2, 3.0, "float"),
    "n_conf": (2, 15, "int"),
    "max_hold": (5, 40, "int"),
}


def indicators(df, n_ref, exp_mult, n_conf, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    tr_median = tr.rolling(n_ref, min_periods=n_ref).median()

    range_ = (high - low).replace(0, np.nan)
    close_pos = (close - low) / range_

    close_ref = close.shift(n_conf)

    tr_avg3 = tr.rolling(3, min_periods=3).mean()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["tr_median"] = tr_median
    out["close_pos"] = close_pos
    out["close_ref"] = close_ref
    out["tr_avg3"] = tr_avg3
    out["expansion_ratio"] = tr / tr_median
    return out


def generate_signals(df, n_ref, exp_mult, n_conf, max_hold):
    ind = indicators(df, n_ref, exp_mult, n_conf, max_hold)

    close = df["close"]
    low = df["low"]

    tr = ind["tr"]
    tr_median = ind["tr_median"]
    close_pos = ind["close_pos"]
    close_ref = ind["close_ref"]
    tr_avg3 = ind["tr_avg3"]

    valid = tr_median.notna() & close_pos.notna() & close_ref.notna()

    entry_cond = (
        valid
        & (tr > exp_mult * tr_median)
        & (close_pos > 0.66)
        & (close > close_ref)
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    close_vals = close.values
    low_vals = low.values
    tr_avg3_vals = tr_avg3.values
    tr_median_vals = tr_median.values
    entry_vals = entry_cond.values

    in_position = False
    entry_idx = -1
    signal_low = np.nan

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iat[i] = True
                in_position = True
                entry_idx = i
                signal_low = low_vals[i]
        else:
            bars_held = i - entry_idx
            exhaustion = (
                not np.isnan(tr_avg3_vals[i])
                and not np.isnan(tr_median_vals[i])
                and tr_avg3_vals[i] < tr_median_vals[i]
            )
            stop_hit = close_vals[i] < signal_low
            time_hit = bars_held >= max_hold

            if exhaustion or stop_hit or time_hit:
                exits.iat[i] = True
                in_position = False
                entry_idx = -1
                signal_low = np.nan

    return entries, exits