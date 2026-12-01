import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_len": (5, 30, "int"),
    "lookback": (40, 200, "int"),
    "pct_low": (10.0, 40.0, "float"),
    "breakout_len": (5, 40, "int"),
    "atr_mult": (1.5, 5.0, "float"),
}


def indicators(df, vol_len, lookback, pct_low, breakout_len, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    log_ret = np.log(close / close.shift(1))
    rv = log_ret.rolling(vol_len).std()

    rv_low_threshold = rv.rolling(lookback).quantile(pct_low / 100.0)
    rv_high_threshold = rv.rolling(lookback).quantile(0.80)

    compression = rv <= rv_low_threshold

    prior_high = high.rolling(breakout_len).max().shift(1)
    breakout = close > prior_high

    vol_median20 = volume.rolling(20).median().shift(1)
    volume_confirm = volume > vol_median20

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["rv"] = rv
    out["rv_low_threshold"] = rv_low_threshold
    out["rv_high_threshold"] = rv_high_threshold
    out["compression"] = compression.astype(float)
    out["prior_high"] = prior_high
    out["breakout"] = breakout.astype(float)
    out["vol_median20"] = vol_median20
    out["volume_confirm"] = volume_confirm.astype(float)
    out["atr14"] = atr14
    return out


def generate_signals(df, vol_len, lookback, pct_low, breakout_len, atr_mult):
    ind = indicators(df, vol_len, lookback, pct_low, breakout_len, atr_mult)

    close = df["close"].values
    high = df["high"].values
    n = len(df)

    compression = ind["compression"].values
    breakout = ind["breakout"].values
    volume_confirm = ind["volume_confirm"].values
    rv = ind["rv"].values
    rv_high_threshold = ind["rv_high_threshold"].values
    atr14 = ind["atr14"].values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    trade_high = -np.inf

    for i in range(n):
        if np.isnan(atr14[i]) or np.isnan(rv_high_threshold[i]) or np.isnan(rv[i]):
            continue

        if in_position:
            if high[i] > trade_high:
                trade_high = high[i]
            trailing_stop = trade_high - atr_mult * atr14[i]
            vol_exhausted = rv[i] >= rv_high_threshold[i]
            if close[i] < trailing_stop or vol_exhausted:
                exits[i] = True
                in_position = False
                trade_high = -np.inf
            continue

        if compression[i] == 1.0 and breakout[i] == 1.0 and volume_confirm[i] == 1.0:
            entries[i] = True
            in_position = True
            trade_high = high[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits