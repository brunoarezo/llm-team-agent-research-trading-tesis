import pandas as pd
import numpy as np

PARAM_SPACE = {
    "push_bars": (4, 20, "int"),
    "atr_window": (8, 40, "int"),
    "push_z": (1.0, 3.5, "float"),
    "hold_max": (5, 40, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, push_bars, atr_window, push_z, hold_max, stop_atr):
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(atr_window, min_periods=atr_window).mean()

    net_move = close - close.shift(push_bars)
    norm_push = net_move / atr

    tr_contracting = tr < tr.shift(1)

    out = pd.DataFrame(index=df.index.copy())
    out["true_range"] = tr
    out["atr"] = atr
    out["net_move"] = net_move
    out["norm_push"] = norm_push
    out["tr_contracting"] = tr_contracting.astype(float)
    out["close_ref_push_bars_ago"] = close.shift(push_bars)

    return out


def generate_signals(df, push_bars, atr_window, push_z, hold_max, stop_atr):
    ind = indicators(df, push_bars, atr_window, push_z, hold_max, stop_atr)

    close = df["close"]
    n = len(df)

    entry_cond = (ind["norm_push"] < -push_z) & (ind["tr_contracting"] > 0.5)
    entry_cond = entry_cond.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    atr_vals = ind["atr"].to_numpy()
    entry_cond_vals = entry_cond.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0
    entry_price = np.nan
    entry_atr = np.nan
    target_price = np.nan

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_pos = 0
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                ref_idx = i - push_bars
                if ref_idx >= 0:
                    target_price = close_vals[ref_idx]
                else:
                    target_price = entry_price
        else:
            bars_in_pos += 1
            stop_level = entry_price - stop_atr * entry_atr if not np.isnan(entry_atr) else -np.inf
            reached_target = close_vals[i] >= target_price if not np.isnan(target_price) else False
            hit_stop = close_vals[i] < stop_level
            time_up = bars_in_pos >= hold_max

            if reached_target or hit_stop or time_up:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
                entry_price = np.nan
                entry_atr = np.nan
                target_price = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits