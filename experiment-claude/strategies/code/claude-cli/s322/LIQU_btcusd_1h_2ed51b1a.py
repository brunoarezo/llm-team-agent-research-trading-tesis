import pandas as pd
import numpy as np

PARAM_SPACE = {
    "act_win": (50, 400, "int"),
    "act_pct": (0.10, 0.40, "float"),
    "ret_n": (3, 30, "int"),
    "hold_bars": (3, 30, "int"),
    "tp_atr": (0.5, 4.0, "float"),
}


def indicators(df, act_win, act_pct, ret_n, hold_bars, tp_atr):
    eps = 1e-12

    act = df["volume"]
    act_rank = act.rolling(act_win, min_periods=act_win).apply(
        lambda x: (x[-1] > x).sum() / (len(x) - 1) if len(x) > 1 else np.nan,
        raw=True,
    )

    ret_n_int = int(round(ret_n))
    ret = df["close"] / df["close"].shift(ret_n_int) - 1.0

    close_pos = (df["close"] - df["low"]) / (df["high"] - df["low"] + eps)

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(24, min_periods=24).mean()

    out = pd.DataFrame(index=df.index)
    out["act_rank"] = act_rank
    out["ret_n"] = ret
    out["close_pos"] = close_pos
    out["atr24"] = atr
    return out


def generate_signals(df, act_win, act_pct, ret_n, hold_bars, tp_atr):
    ind = indicators(df, act_win, act_pct, ret_n, hold_bars, tp_atr)

    low_activity = ind["act_rank"] < act_pct
    retreat = ind["ret_n"] < 0
    lower_half = ind["close_pos"] < 0.5

    raw_entry = (low_activity & retreat & lower_half).fillna(False)

    entries = raw_entry.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    hold_bars_int = int(round(hold_bars))
    atr = ind["atr24"]
    close = df["close"]

    entry_idx = np.flatnonzero(entries.to_numpy())
    in_pos = False
    pos_entry_i = -1
    pos_entry_close = np.nan

    entries_arr = entries.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()

    for i in range(n):
        if not in_pos and entries_arr[i]:
            in_pos = True
            pos_entry_i = i
            pos_entry_close = close_arr[i]
            continue
        if in_pos:
            bars_elapsed = i - pos_entry_i
            tp_level = pos_entry_close + tp_atr * (
                atr_arr[pos_entry_i] if not np.isnan(atr_arr[pos_entry_i]) else 0.0
            )
            hit_time = bars_elapsed >= hold_bars_int
            hit_tp = close_arr[i] > tp_level
            if hit_time or hit_tp:
                exits_arr[i] = True
                in_pos = False

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits