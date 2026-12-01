import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_window": (10, 60, "int"),
    "thrust_atr": (0.5, 2.0, "float"),
    "vol_window": (20, 100, "int"),
    "vol_quantile": (0.2, 0.5, "float"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, atr_window, thrust_atr, vol_window, vol_quantile, hold_bars):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_window, min_periods=atr_window).mean()

    bar_return = (close / open_) - 1.0
    thrust_threshold = -thrust_atr * (atr / close)

    vol_rank = volume.rolling(vol_window, min_periods=vol_window).quantile(vol_quantile)

    rng = (high - low).replace(0, np.nan)
    close_position = (close - low) / rng
    close_position = close_position.fillna(0.5)

    midpoint = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_return
    out["atr"] = atr
    out["thrust_threshold"] = thrust_threshold
    out["volume"] = volume
    out["vol_rank_threshold"] = vol_rank
    out["close_position"] = close_position
    out["midpoint"] = midpoint
    return out


def generate_signals(df, atr_window, thrust_atr, vol_window, vol_quantile, hold_bars):
    ind = indicators(df, atr_window, thrust_atr, vol_window, vol_quantile, hold_bars)

    thrust_cond = ind["bar_return"] < ind["thrust_threshold"]
    thin_tape_cond = ind["volume"] < ind["vol_rank_threshold"]
    sold_close_cond = ind["close_position"] < 0.35

    valid = ind["atr"].notna() & ind["vol_rank_threshold"].notna()

    entry_cond = thrust_cond & thin_tape_cond & sold_close_cond & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    entry_arr = entry_cond.values
    midpoint_arr = ind["midpoint"].values

    in_position = False
    bars_in_position = 0
    target_midpoint = np.nan

    for i in range(n):
        if in_position:
            bars_in_position += 1
            hit_target = close[i] > target_midpoint
            time_stop = bars_in_position >= hold_bars
            if hit_target or time_stop:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0
                target_midpoint = np.nan
            continue

        if entry_arr[i]:
            entries.iloc[i] = True
            in_position = True
            bars_in_position = 0
            target_midpoint = midpoint_arr[i]

    return entries, exits