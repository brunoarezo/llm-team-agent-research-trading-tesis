import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (5, 20, "int"),
    "pct_thr": (0.05, 0.35, "float"),
    "lookback": (20, 100, "int"),
    "chan_n": (10, 60, "int"),
    "trend_n": (50, 300, "int"),
}


def indicators(df, vol_n, pct_thr, lookback, chan_n, trend_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_n).std()

    def _pct_rank(x):
        last = x[-1]
        return np.mean(x <= last)

    vol_percentile = realized_vol.rolling(lookback).apply(_pct_rank, raw=True)
    compression = vol_percentile <= pct_thr

    chan_high_prior = high.rolling(chan_n).max().shift(1)
    chan_low_prior = low.rolling(chan_n).min().shift(1)
    trend_ma = close.rolling(trend_n).mean()

    breakout_up = close > chan_high_prior
    trend_ok = close > trend_ma

    raw_signal = compression & breakout_up & trend_ok

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_percentile"] = vol_percentile
    out["compression"] = compression.astype(float)
    out["chan_high_prior"] = chan_high_prior
    out["chan_low_prior"] = chan_low_prior
    out["trend_ma"] = trend_ma
    out["breakout_up"] = breakout_up.astype(float)
    out["trend_ok"] = trend_ok.astype(float)
    out["raw_signal"] = raw_signal.astype(float)
    return out


def generate_signals(df, vol_n, pct_thr, lookback, chan_n, trend_n):
    ind = indicators(df, vol_n, pct_thr, lookback, chan_n, trend_n)
    raw_signal = ind["raw_signal"].fillna(0).astype(bool)

    entries = raw_signal.shift(1).fillna(False).astype(bool)

    close = df["close"]
    low = df["low"]
    chan_low_prior = low.rolling(chan_n).min().shift(1)
    exits = (close < chan_low_prior).fillna(False)

    return entries, exits