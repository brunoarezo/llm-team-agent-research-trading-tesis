import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (100, 300, "int"),
    "ma_short": (10, 40, "int"),
    "slope_period": (10, 40, "int"),
    "atr_period": (10, 30, "int"),
    "max_bars": (10, 60, "int"),
}


def indicators(df, ma_long, ma_short, slope_period, atr_period, max_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma_long_s = close.rolling(ma_long).mean()
    ma_long_ref = ma_long_s.shift(slope_period)
    ma_short_s = close.rolling(ma_short).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    highest_prior = high.rolling(ma_short).max().shift(1)
    target = highest_prior + atr

    out = pd.DataFrame(
        {
            "ma_long": ma_long_s,
            "ma_long_ref": ma_long_ref,
            "ma_short": ma_short_s,
            "atr": atr,
            "highest_prior": highest_prior,
            "target": target,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_long, ma_short, slope_period, atr_period, max_bars):
    ind = indicators(df, ma_long, ma_short, slope_period, atr_period, max_bars)

    close = df["close"]
    open_ = df["open"]
    low = df["low"]

    trend_up = ind["ma_long"] > ind["ma_long_ref"]
    above_trend = close > ind["ma_long"]
    trend_ok = trend_up & above_trend

    touched_fast_ma = low <= ind["ma_short"]
    bullish_close = close > open_

    entries = (trend_ok & touched_fast_ma & bullish_close).fillna(False)

    exit_target = (close > ind["target"]).fillna(False)
    exit_trend_invalid = (close < ind["ma_long"]).fillna(False)
    exit_time = entries.shift(max_bars, fill_value=False)

    exits = (exit_target | exit_trend_invalid | exit_time).fillna(False)

    return entries, exits