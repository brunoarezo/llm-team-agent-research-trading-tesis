import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_bars": (2, 8, "int"),
    "drop_atr": (0.8, 3.0, "float"),
    "tick_pctl": (0.75, 0.97, "float"),
    "ma_exit": (5, 30, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, drop_bars, drop_atr, tick_pctl, ma_exit, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    cum_ret_atr = (close - close.shift(drop_bars)) / atr

    vol_rank = volume.rolling(500, min_periods=50).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )

    ma_exit_line = close.rolling(ma_exit, min_periods=ma_exit).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["cum_ret_atr"] = cum_ret_atr
    out["vol_rank"] = vol_rank
    out["ma_exit"] = ma_exit_line
    out["prev_high"] = high.shift(1)
    return out


def generate_signals(df, drop_bars, drop_atr, tick_pctl, ma_exit, hold_max):
    ind = indicators(df, drop_bars, drop_atr, tick_pctl, ma_exit, hold_max)
    close = df["close"]
    high = df["high"]

    cond_drop = ind["cum_ret_atr"] <= -drop_atr
    cond_vol = ind["vol_rank"] >= tick_pctl
    cond_reversal = close > ind["prev_high"]

    entries = (cond_drop & cond_vol & cond_reversal).fillna(False)

    ma_exit_line = ind["ma_exit"]
    exit_condition = (close > ma_exit_line) & (close < close.shift(1))
    exit_condition = exit_condition.fillna(False)

    entries_arr = entries.to_numpy()
    exit_arr = exit_condition.to_numpy()
    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if exit_arr[i] or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
            continue

        if entries_arr[i]:
            in_position = True
            bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits