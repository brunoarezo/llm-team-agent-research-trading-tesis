import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_win": (10, 60, "int"),
    "k_sigma": (1.0, 3.5, "float"),
    "exp_mult": (1.0, 2.5, "float"),
    "max_hold": (5, 60, "int"),
}


def indicators(df, ma_win, k_sigma, exp_mult, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_win, min_periods=ma_win).mean()
    sd = close.rolling(ma_win, min_periods=ma_win).std()
    lower_band = ma - k_sigma * sd

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = true_range.rolling(ma_win, min_periods=ma_win).mean()

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["true_range"] = true_range
    out["atr"] = atr
    out["close_pos"] = close_pos
    return out


def generate_signals(df, ma_win, k_sigma, exp_mult, max_hold):
    close = df["close"]
    ind = indicators(df, ma_win, k_sigma, exp_mult, max_hold)

    below_band = close < ind["lower_band"]
    expansion = ind["true_range"] > (exp_mult * ind["atr"])
    capitulation = ind["close_pos"] <= (1.0 / 3.0)

    valid = ind["ma"].notna() & ind["sd"].notna() & ind["atr"].notna() & ind["close_pos"].notna()

    entries = below_band & expansion & capitulation & valid
    entries = entries.fillna(False)

    reversion = (close > ind["ma"]) & ind["ma"].notna()

    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if reversion.iloc[i] or bars_held >= max_hold:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries.iloc[i]:
                in_position = True
                bars_held = 0

    return entries, exits