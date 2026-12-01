import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (80, 400, "int"),
    "confirm_bars": (3, 30, "int"),
    "atr_window": (5, 30, "int"),
    "atr_cap": (1.1, 3.0, "float"),
}


def indicators(df, ma_long, confirm_bars, atr_window, atr_cap):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_long).mean()

    prev_close = close.shift(confirm_bars)

    prev_close_1 = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close_1).abs(),
            (low - prev_close_1).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_window).mean()
    atr_median = atr.rolling(ma_long).median()
    atr_threshold = atr_median * atr_cap

    out = pd.DataFrame(
        {
            "ma_long": ma,
            "prev_close_confirm": prev_close,
            "atr": atr,
            "atr_median": atr_median,
            "atr_threshold": atr_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_long, confirm_bars, atr_window, atr_cap):
    ind = indicators(df, ma_long, confirm_bars, atr_window, atr_cap)
    close = df["close"]

    above_ma = close > ind["ma_long"]
    confirm_drift = close > ind["prev_close_confirm"]
    calm_vol = ind["atr"] < ind["atr_threshold"]

    valid = ind["ma_long"].notna() & ind["prev_close_confirm"].notna() & ind["atr"].notna() & ind["atr_threshold"].notna()

    entries = above_ma & confirm_drift & calm_vol & valid
    entries = entries.fillna(False)

    exit_below_ma = close < ind["ma_long"]
    exit_vol_spike = ind["atr"] > ind["atr_threshold"]

    exits = (exit_below_ma | exit_vol_spike) & valid
    exits = exits.fillna(False)

    return entries, exits