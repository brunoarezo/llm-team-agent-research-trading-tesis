import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (10, 40, "int"),
    "ma_slow": (50, 150, "int"),
    "atr_n": (7, 25, "int"),
    "pull_n": (5, 30, "int"),
    "depth_min": (0.5, 1.5, "float"),
}

_DEPTH_MAX = 2.5
_HOLD_MAX = 30


def indicators(df, ma_fast, ma_slow, atr_n, pull_n, depth_min):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma_fast = close.rolling(ma_fast).mean()
    sma_slow = close.rolling(ma_slow).mean()

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    pull_high = high.rolling(pull_n).max()
    depth = (pull_high - close) / atr

    regime_up = sma_fast > sma_slow
    bar_up = close > df["open"]

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["atr"] = atr
    out["pull_high"] = pull_high
    out["depth"] = depth
    out["regime_up"] = regime_up
    out["bar_up"] = bar_up
    return out


def generate_signals(df, ma_fast, ma_slow, atr_n, pull_n, depth_min):
    ind = indicators(df, ma_fast, ma_slow, atr_n, pull_n, depth_min)

    regime_up = ind["regime_up"].fillna(False)
    depth = ind["depth"]
    bar_up = ind["bar_up"].fillna(False)

    valid_depth = depth.notna()
    in_depth_band = valid_depth & (depth >= depth_min) & (depth <= _DEPTH_MAX)

    entries = regime_up & in_depth_band & bar_up
    entries = entries.fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    pull_high_arr = ind["pull_high"].to_numpy()
    regime_up_arr = regime_up.to_numpy()
    entries_arr = entries.to_numpy()

    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    target_high = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = (not np.isnan(target_high)) and (close[i] > target_high)
            regime_broken = not regime_up_arr[i]
            timed_out = bars_held >= _HOLD_MAX

            if hit_target or regime_broken or timed_out:
                exits[i] = True
                in_position = False
                entry_idx = -1
                target_high = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            target_high = pull_high_arr[i]

    exits_series = pd.Series(exits, index=df.index)
    entries_series = entries.astype(bool)

    return entries_series, exits_series