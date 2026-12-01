import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w_fast": (3, 20, "int"),
    "w_slow": (30, 120, "int"),
    "vol_mult": (1.1, 2.5, "float"),
    "n_dn": (1, 3, "int"),
    "hold": (4, 24, "int"),
}


def indicators(df, w_fast, w_slow, vol_mult, n_dn, hold):
    close = df["close"]
    open_ = df["open"]

    log_ret = np.log(close / close.shift(1))

    sd_fast = log_ret.rolling(window=w_fast, min_periods=w_fast).std()
    sd_slow = log_ret.rolling(window=w_slow, min_periods=w_slow).std()

    vol_ratio = sd_fast / sd_slow

    ma20 = close.rolling(window=20, min_periods=20).mean()

    # n_dn strictly descending closes immediately prior to current bar
    # count consecutive strictly-decreasing steps ending at previous bar
    diff = close.diff()
    down_step = (diff < 0).astype(int)

    # run length of consecutive down steps ending at each bar (prior to current)
    down_run = down_step.copy().astype(float)
    grp = (down_step == 0).cumsum()
    down_run = down_step.groupby(grp).cumsum()

    # at bar t, we need the n_dn closes immediately before current bar (t-1, t-2, ... t-n_dn)
    # strictly descending means down_run.shift(1) >= n_dn
    prior_down_run = down_run.shift(1)

    reversal_bar = (close > open_) & (close > close.shift(1))

    is_midnight = df.index.hour == 0

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["sd_fast"] = sd_fast
    out["sd_slow"] = sd_slow
    out["vol_ratio"] = vol_ratio
    out["ma20"] = ma20
    out["prior_down_run"] = prior_down_run
    out["reversal_bar"] = reversal_bar
    out["is_midnight"] = is_midnight

    return out


def generate_signals(df, w_fast, w_slow, vol_mult, n_dn, hold):
    close = df["close"]
    ind = indicators(df, w_fast, w_slow, vol_mult, n_dn, hold)

    vol_ratio = ind["vol_ratio"]
    ma20 = ind["ma20"]
    prior_down_run = ind["prior_down_run"]
    reversal_bar = ind["reversal_bar"]
    is_midnight = ind["is_midnight"]

    valid = vol_ratio.notna() & ma20.notna() & prior_down_run.notna()

    cond_vol = vol_ratio > vol_mult
    cond_dn = prior_down_run >= n_dn
    cond_rev = reversal_bar
    cond_below_ma = close < ma20
    cond_not_midnight = ~is_midnight

    entry_signal = valid & cond_vol & cond_dn & cond_rev & cond_below_ma & cond_not_midnight

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    pending_exit = False

    idx_arr = df.index
    is_midnight_arr = is_midnight.values
    close_arr = close.values
    ma20_arr = ma20.values
    entry_signal_arr = entry_signal.values

    for i in range(n):
        if pending_exit:
            # defer exit from midnight bar to next operable bar
            if not is_midnight_arr[i]:
                exits.iloc[i] = True
                in_position = False
                pending_exit = False
                entry_idx = -1
                continue
            else:
                # still midnight (shouldn't normally repeat), keep waiting
                continue

        if in_position:
            bars_held = i - entry_idx
            exit_condition = False
            if not np.isnan(ma20_arr[i]) and close_arr[i] > ma20_arr[i]:
                exit_condition = True
            if bars_held >= hold:
                exit_condition = True

            if exit_condition:
                if is_midnight_arr[i]:
                    pending_exit = True
                else:
                    exits.iloc[i] = True
                    in_position = False
                    entry_idx = -1
            continue

        if not in_position and entry_signal_arr[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i

    return entries, exits