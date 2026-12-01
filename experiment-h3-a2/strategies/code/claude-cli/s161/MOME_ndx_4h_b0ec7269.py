import numpy as np
import pandas as pd

PARAM_SPACE = {
    "mom_n": (8, 40, "int"),
    "vol_mult": (0.3, 2.5, "float"),
    "trend_n": (20, 100, "int"),
    "atr_mult": (1.5, 4.0, "float"),
}


def indicators(df, mom_n, vol_mult, trend_n, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    log_ret = np.log(close / close.shift(1))

    mom_ret = np.log(close / close.shift(mom_n))
    ret_std = log_ret.rolling(mom_n).std()
    vol_threshold = vol_mult * ret_std

    sma_trend = close.rolling(trend_n).mean()

    vol_recent = volume.rolling(5).mean()
    vol_base = volume.rolling(mom_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(20).mean()

    out = pd.DataFrame(index=df.index)
    out["mom_ret"] = mom_ret
    out["vol_threshold"] = vol_threshold
    out["sma_trend"] = sma_trend
    out["vol_recent"] = vol_recent
    out["vol_base"] = vol_base
    out["atr"] = atr
    out["atr_stop_dist"] = atr_mult * atr
    return out


def generate_signals(df, mom_n, vol_mult, trend_n, atr_mult):
    close = df["close"]
    ind = indicators(df, mom_n, vol_mult, trend_n, atr_mult)

    mom_ret = ind["mom_ret"]
    vol_threshold = ind["vol_threshold"]
    sma_trend = ind["sma_trend"]
    vol_recent = ind["vol_recent"]
    vol_base = ind["vol_base"]
    atr_stop_dist = ind["atr_stop_dist"]

    mom_positive_strong = (mom_ret > 0) & (mom_ret > vol_threshold)
    above_trend = close > sma_trend
    participation_up = vol_recent > vol_base

    entry_condition = mom_positive_strong & above_trend & participation_up

    exit_condition_signal = (mom_ret <= 0) | (close < sma_trend)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan

    valid = entry_condition.index
    entry_arr = entry_condition.to_numpy()
    exitcond_arr = exit_condition_signal.to_numpy()
    close_arr = close.to_numpy()
    stopdist_arr = atr_stop_dist.to_numpy()

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        price = close_arr[i]
        stop_dist = stopdist_arr[i]

        if in_position:
            stop_hit = (
                not np.isnan(stop_dist)
                and not np.isnan(entry_price)
                and price <= entry_price - stop_dist
            )
            if exitcond_arr[i] or stop_hit:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
        else:
            if entry_arr[i] and not np.isnan(price):
                entries_arr[i] = True
                in_position = True
                entry_price = price

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits