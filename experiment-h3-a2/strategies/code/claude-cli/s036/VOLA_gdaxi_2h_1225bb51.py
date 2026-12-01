import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 30, "int"),
    "m": (30, 120, "int"),
    "p": (10, 40, "float"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=n, min_periods=n).mean()


def indicators(df, n, m, p):
    atr = _atr(df, n)

    low_pct = p / 100.0
    high_pct = (100.0 - p) / 100.0

    atr_pctl_low = atr.rolling(window=m, min_periods=m).quantile(low_pct)
    atr_pctl_high = atr.rolling(window=m, min_periods=m).quantile(high_pct)

    compression = atr <= atr_pctl_low
    expansion_done = atr >= atr_pctl_high

    rolling_high = df["high"].rolling(window=n, min_periods=n).max()
    rolling_low = df["low"].rolling(window=n, min_periods=n).min()
    vol_median = df["volume"].rolling(window=n, min_periods=n).median()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pctl_low"] = atr_pctl_low
    out["atr_pctl_high"] = atr_pctl_high
    out["compression"] = compression.astype(float)
    out["expansion_done"] = expansion_done.astype(float)
    out["rolling_high_prev"] = rolling_high.shift(1)
    out["rolling_low_prev"] = rolling_low.shift(1)
    out["vol_median_prev"] = vol_median.shift(1)

    return out


def generate_signals(df, n, m, p):
    ind = indicators(df, n, m, p)

    breakout = df["close"] > ind["rolling_high_prev"]
    volume_confirm = df["volume"] > ind["vol_median_prev"]
    compression = ind["compression"] == 1.0

    entries = compression & breakout & volume_confirm
    entries = entries.fillna(False)

    breakdown = df["close"] < ind["rolling_low_prev"]
    expansion_done = ind["expansion_done"] == 1.0

    exits = breakdown | expansion_done
    exits = exits.fillna(False)

    return entries, exits