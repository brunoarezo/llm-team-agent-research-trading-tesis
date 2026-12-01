import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_lookback": (10, 60, "int"),
    "vol_pct": (0.15, 0.55, "float"),
    "atr_period": (7, 28, "int"),
    "r_mult": (0.3, 2.0, "float"),
    "exit_ma": (5, 30, "int"),
}


def indicators(df, vol_lookback, vol_pct, atr_period, r_mult, exit_ma):
    close = df["close"]
    volume = df["volume"]
    high = df["high"]
    low = df["low"]

    down1 = close < close.shift(1)
    down_streak3 = down1 & down1.shift(1).fillna(False) & down1.shift(2).fillna(False)

    up1 = close > close.shift(1)
    up_streak2 = up1 & up1.shift(1).fillna(False)

    vol3_avg = (volume + volume.shift(1) + volume.shift(2)) / 3.0

    vol_threshold = volume.rolling(vol_lookback, min_periods=vol_lookback).quantile(vol_pct)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    ret3 = (close - close.shift(3)) / close.shift(3)
    atr_ratio_price = atr / close
    ret3_threshold = -r_mult * atr_ratio_price

    exit_sma = close.rolling(exit_ma, min_periods=exit_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["down_streak3"] = down_streak3.astype(float)
    out["up_streak2"] = up_streak2.astype(float)
    out["vol3_avg"] = vol3_avg
    out["vol_threshold"] = vol_threshold
    out["ret3"] = ret3
    out["ret3_threshold"] = ret3_threshold
    out["atr"] = atr
    out["exit_sma"] = exit_sma
    return out


def generate_signals(df, vol_lookback, vol_pct, atr_period, r_mult, exit_ma):
    close = df["close"]
    ind = indicators(df, vol_lookback, vol_pct, atr_period, r_mult, exit_ma)

    valid = ind["vol_threshold"].notna() & ind["ret3_threshold"].notna() & ind["exit_sma"].notna()

    low_activity = ind["vol3_avg"] < ind["vol_threshold"]
    forced_selloff = ind["ret3"] < ind["ret3_threshold"]

    entries = (ind["down_streak3"].astype(bool) & low_activity & forced_selloff & valid).fillna(False)

    exits = ((close > ind["exit_sma"]) | ind["up_streak2"].astype(bool)).fillna(False)

    entries = entries.reindex(df.index, fill_value=False)
    exits = exits.reindex(df.index, fill_value=False)

    return entries, exits