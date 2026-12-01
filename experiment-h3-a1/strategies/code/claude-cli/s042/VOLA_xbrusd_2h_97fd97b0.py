import pandas as pd
import numpy as np

PARAM_SPACE = {
    "s": (2, 6, "int"),
    "n": (10, 40, "int"),
    "f": (1.1, 2.5, "float"),
    "d": (0.3, 2.0, "float"),
    "hold_bars": (3, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, s, n, f, d, hold_bars):
    tr = _true_range(df)
    atr_n = tr.rolling(window=n, min_periods=n).mean()
    tr_mean_s = tr.rolling(window=s, min_periods=s).mean()

    ret_pct = df["close"].pct_change()
    cum_ret_s = ret_pct.rolling(window=s, min_periods=s).sum()

    expansion_ratio = tr_mean_s / atr_n
    net_move_abs_pct = cum_ret_s.abs() * 100.0

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_n"] = atr_n
    out["tr_mean_s"] = tr_mean_s
    out["expansion_ratio"] = expansion_ratio
    out["cum_ret_s"] = cum_ret_s
    out["net_move_abs_pct"] = net_move_abs_pct
    return out


def generate_signals(df, s, n, f, d, hold_bars):
    ind = indicators(df, s, n, f, d, hold_bars)

    expansion = ind["tr_mean_s"] > (f * ind["atr_n"])
    no_net_direction = ind["net_move_abs_pct"] < d

    valid = ind["atr_n"].notna() & ind["tr_mean_s"].notna() & ind["cum_ret_s"].notna()

    entries = expansion & no_net_direction & valid
    entries = entries.fillna(False)

    range_back_to_normal = ind["tr_mean_s"] < ind["atr_n"]
    range_exit = range_back_to_normal & valid
    range_exit = range_exit.fillna(False)

    n_rows = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    in_position = False
    position_start = -1

    exit_arr = range_exit.to_numpy()
    entries_arr = entries.to_numpy()
    exits_arr = np.zeros(n_rows, dtype=bool)

    for i in range(n_rows):
        if not in_position and entries_arr[i]:
            in_position = True
            position_start = i
            continue

        if in_position:
            bars_since_entry = i - position_start
            timed_out = bars_since_entry >= hold_bars
            if exit_arr[i] or timed_out:
                exits_arr[i] = True
                in_position = False
                position_start = -1

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits