import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ema_len": (80, 1200, "int"),
    "lookback": (30, 550, "int"),
    "entry_thr": (0.3, 2.5, "float"),
    "atr_mult": (1.5, 10.0, "float"),
    "atr_len": (30, 300, "int"),
}


def indicators(df, ema_len, lookback, entry_thr, atr_mult, atr_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ema = close.ewm(span=ema_len, adjust=False, min_periods=ema_len).mean()

    log_close = np.log(close)
    log_ret = log_close.diff()

    mom = log_close - log_close.shift(lookback)
    vol = log_ret.rolling(lookback, min_periods=lookback).std()
    norm_mom = mom / (vol * math.sqrt(lookback))

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    out = pd.DataFrame(index=df.index)
    out["ema"] = ema
    out["norm_mom"] = norm_mom
    out["atr"] = atr
    out["close_above_ema"] = (close > ema).astype(float)
    return out


def generate_signals(df, ema_len, lookback, entry_thr, atr_mult, atr_len):
    close = df["close"]
    ind = indicators(df, ema_len, lookback, entry_thr, atr_mult, atr_len)

    ema = ind["ema"]
    norm_mom = ind["norm_mom"]
    atr = ind["atr"]

    trend_ok = close > ema
    momentum_ok = norm_mom > entry_thr
    raw_entry = (trend_ok & momentum_ok).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    running_max_close = np.nan

    close_vals = close.values
    atr_vals = atr.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                running_max_close = close_vals[i]
        else:
            if close_vals[i] > running_max_close:
                running_max_close = close_vals[i]
            stop_level = running_max_close - atr_mult * atr_vals[i]
            if not np.isnan(stop_level) and close_vals[i] < stop_level:
                exits.iloc[i] = True
                in_position = False
                running_max_close = np.nan

    return entries, exits