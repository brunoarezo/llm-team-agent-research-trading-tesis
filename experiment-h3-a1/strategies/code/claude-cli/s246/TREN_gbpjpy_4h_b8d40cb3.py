import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ema_slow": (50, 150, "int"),
    "vol_n": (5, 20, "int"),
    "vol_lookback": (40, 150, "int"),
    "pull_n": (2, 10, "int"),
    "vol_mult": (1.2, 2.5, "float"),
}


def indicators(df, ema_slow, vol_n, vol_lookback, pull_n, vol_mult):
    close = df["close"]

    ema_slow_val = close.ewm(span=ema_slow, adjust=False).mean()

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_n).std()
    vol_median = realized_vol.rolling(vol_lookback).median()

    pull_ret = close - close.shift(pull_n)

    out = pd.DataFrame(index=df.index)
    out["ema_slow"] = ema_slow_val
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    out["vol_ratio"] = realized_vol / vol_median
    out["pull_ret"] = pull_ret
    out["trend_regime"] = close > ema_slow_val
    out["calm_regime"] = realized_vol < vol_median
    out["vol_spike_level"] = vol_median * vol_mult

    return out


def generate_signals(df, ema_slow, vol_n, vol_lookback, pull_n, vol_mult):
    close = df["close"]

    ind = indicators(df, ema_slow, vol_n, vol_lookback, pull_n, vol_mult)

    trend_regime = ind["trend_regime"]
    calm_regime = ind["calm_regime"]
    pullback = ind["pull_ret"] < 0
    vol_spike = ind["realized_vol"] > ind["vol_spike_level"]

    valid = ind["ema_slow"].notna() & ind["realized_vol"].notna() & ind["vol_median"].notna()

    entries = trend_regime & calm_regime & pullback & valid
    entries = entries.fillna(False)

    exit_trend_break = ~trend_regime
    exit_vol_spike = vol_spike

    exits = (exit_trend_break | exit_vol_spike) & valid
    exits = exits.fillna(False)

    return entries, exits