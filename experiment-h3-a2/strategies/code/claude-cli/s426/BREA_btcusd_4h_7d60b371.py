import pandas as pd
import numpy as np

PARAM_SPACE = {
    "prior_bars": (4, 36, "int"),
    "clv_min": (0.4, 0.9, "float"),
    "exit_ma": (4, 30, "int"),
    "hold_max": (4, 30, "int"),
}


def indicators(df, prior_bars, clv_min, exit_ma, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prior_high = high.shift(1).rolling(window=prior_bars, min_periods=prior_bars).max()

    rng = high - low
    clv = (close - low) / rng
    clv = clv.where(rng != 0, np.nan)

    exit_ma_series = close.rolling(window=exit_ma, min_periods=exit_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["prior_high"] = prior_high
    out["range"] = rng
    out["clv"] = clv
    out["exit_ma"] = exit_ma_series
    out["breakout_margin"] = close - prior_high
    return out


def generate_signals(df, prior_bars, clv_min, exit_ma, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prior_high = high.shift(1).rolling(window=prior_bars, min_periods=prior_bars).max()

    rng = high - low
    clv = (close - low) / rng
    valid_range = rng > 0

    breakout = close > prior_high
    strong_close = valid_range & (clv >= clv_min)

    entries = (breakout & strong_close).fillna(False)

    exit_ma_series = close.rolling(window=exit_ma, min_periods=exit_ma).mean()
    ma_exit = (close < exit_ma_series).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    ma_exit_arr = ma_exit.to_numpy()

    for i in range(n):
        if in_position:
            bars_held += 1
            if ma_exit_arr[i] or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                continue
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    return entries, exits