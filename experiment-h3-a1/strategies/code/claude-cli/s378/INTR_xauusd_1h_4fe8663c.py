import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "fix_hour": (13, 16, "int"),
    "pre_bars": (2, 5, "int"),
    "disloc_mult": (0.8, 2.5, "float"),
    "hold_bars": (1, 4, "int"),
    "stop_mult": (1.0, 4.0, "float"),
}


def indicators(df, fix_hour, pre_bars, disloc_mult, hold_bars, stop_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret1 = close.pct_change()

    pre_window_ret = close.pct_change(pre_bars)

    roll_std_pre_ret = ret1.rolling(pre_bars).sum().rolling(200, min_periods=20).std()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=1).mean()

    is_fix_hour = (df.index.hour == fix_hour).astype(int)
    is_fix_hour = pd.Series(is_fix_hour, index=df.index)

    disloc_score = pre_window_ret / roll_std_pre_ret.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "pre_window_ret": pre_window_ret,
            "roll_std_pre_ret": roll_std_pre_ret,
            "disloc_score": disloc_score,
            "atr14": atr14,
            "is_fix_hour": is_fix_hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, fix_hour, pre_bars, disloc_mult, hold_bars, stop_mult):
    close = df["close"]
    n = len(df)

    ind = indicators(df, fix_hour, pre_bars, disloc_mult, hold_bars, stop_mult)
    is_fix_hour = ind["is_fix_hour"].astype(bool)
    disloc_score = ind["disloc_score"]
    atr14 = ind["atr14"]

    pre_window_ret = ind["pre_window_ret"]
    roll_std_pre_ret = ind["roll_std_pre_ret"]

    valid = (
        pre_window_ret.notna()
        & roll_std_pre_ret.notna()
        & (roll_std_pre_ret > 0)
        & atr14.notna()
    )

    anomalous_drop = (pre_window_ret < 0) & (disloc_score.abs() >= disloc_mult)

    entry_signal = is_fix_hour & anomalous_drop & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_idx_positions = np.where(entry_signal.values)[0]

    low_vals = df["low"].values
    atr_vals = atr14.values
    close_vals = close.values

    for pos in entry_idx_positions:
        if pos >= n - 1:
            continue

        entries.iloc[pos] = True

        entry_close = close_vals[pos]
        stop_level = entry_close - stop_mult * atr_vals[pos]

        planned_exit_pos = min(pos + hold_bars, n - 1)

        exit_pos = None
        for j in range(pos + 1, planned_exit_pos + 1):
            if low_vals[j] <= stop_level:
                exit_pos = j
                break

        if exit_pos is None:
            exit_pos = planned_exit_pos

        exits.iloc[exit_pos] = True

    return entries, exits