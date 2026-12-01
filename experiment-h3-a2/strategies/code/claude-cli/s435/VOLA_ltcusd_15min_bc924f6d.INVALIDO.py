import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_len": (8, 64, "int"),
    "lookback": (30, 200, "int"),
    "vol_q": (0.8, 0.98, "float"),
    "drop_mult": (1.0, 3.0, "float"),
    "hold_bars": (4, 64, "int"),
    "take_mult": (1.0, 3.0, "float"),
}


def indicators(df, vol_len, lookback, vol_q, drop_mult, hold_bars, take_mult):
    vol_len = int(vol_len)
    lookback = int(lookback)
    hold_bars = int(hold_bars)

    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    rv = log_ret.rolling(vol_len, min_periods=vol_len).std()

    vol_thresh = rv.rolling(lookback, min_periods=lookback).quantile(vol_q)

    drop_len = vol_len
    cum_ret = np.log(close / close.shift(drop_len))

    rv_prev = rv.shift(1)
    drop_barrier = -drop_mult * rv_prev * math.sqrt(drop_len)

    out = pd.DataFrame(index=df.index)
    out["rv"] = rv
    out["rv_prev"] = rv_prev
    out["vol_thresh"] = vol_thresh
    out["cum_ret"] = cum_ret
    out["drop_barrier"] = drop_barrier
    out["vol_peak_flag"] = (rv_prev > vol_thresh).astype(float)
    out["drop_flag"] = (cum_ret < drop_barrier).astype(float)
    out["contraction_flag"] = (rv < rv_prev).astype(float)
    return out


def generate_signals(df, vol_len, lookback, vol_q, drop_mult, hold_bars, take_mult):
    vol_len = int(vol_len)
    lookback = int(lookback)
    hold_bars = int(hold_bars)

    ind = indicators(df, vol_len, lookback, vol_q, drop_mult, hold_bars, take_mult)
    close = df["close"]

    cond_vol_peak = ind["rv_prev"] > ind["vol_thresh"]
    cond_drop = ind["cum_ret"] < ind["drop_barrier"]
    cond_contraction = ind["rv"] < ind["rv_prev"]

    valid = ind["rv"].notna() & ind["rv_prev"].notna() & ind["vol_thresh"].notna() & ind["cum_ret"].notna()

    entry_signal = valid & cond_vol_peak & cond_drop & cond_contraction

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_rv = np.nan

    entry_signal_vals = entry_signal.values
    close_vals = close.values
    rv_vals = ind["rv"].values

    for i in range(n):
        if not in_position:
            if entry_signal_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                entry_rv = rv_vals[i]
        else:
            bars_held = i - entry_idx
            price = close_vals[i]

            take_level = entry_price + take_mult * entry_rv * entry_price
            stop_level = entry_price - 2.0 * take_mult * entry_rv * entry_price

            should_exit = False
            if bars_held >= hold_bars:
                should_exit = True
            elif not np.isnan(entry_rv):
                if price > take_level:
                    should_exit = True
                elif price < stop_level:
                    should_exit = True

            if should_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_rv = np.nan

    return entries, exits