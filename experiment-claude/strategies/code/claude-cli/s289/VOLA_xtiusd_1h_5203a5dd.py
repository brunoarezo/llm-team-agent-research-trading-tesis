import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 30, "int"),
    "rank_n": (60, 400, "int"),
    "pct_thr": (10.0, 40.0, "float"),
    "box_n": (5, 40, "int"),
    "exit_atr": (1.0, 5.0, "float"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, atr_n, rank_n, pct_thr, box_n, exit_atr):
    atr = _atr(df, atr_n)

    atr_pctrank = atr.rolling(rank_n, min_periods=rank_n).apply(
        lambda x: (x[:-1] < x[-1]).sum() / (len(x) - 1) * 100.0 if len(x) > 1 else np.nan,
        raw=True,
    )

    box_high_closed = df["high"].shift(1).rolling(box_n, min_periods=box_n).max()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pctrank"] = atr_pctrank
    out["box_high_closed"] = box_high_closed
    out["is_compressed"] = atr_pctrank < pct_thr
    out["is_breakout"] = df["close"] > box_high_closed
    return out


def generate_signals(df, atr_n, rank_n, pct_thr, box_n, exit_atr):
    ind = indicators(df, atr_n, rank_n, pct_thr, box_n, exit_atr)

    raw_entry = (ind["is_compressed"] & ind["is_breakout"]).fillna(False)
    entries = raw_entry.shift(1).fillna(False).astype(bool)

    atr_at_entry = ind["atr"].where(entries).ffill()
    entry_price = df["close"].where(entries).ffill()
    stop_level = entry_price - exit_atr * atr_at_entry

    hold_max = box_n * 3

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_pos = False
    bars_in_pos = 0
    entry_stop = np.nan

    close_vals = df["close"].values
    entries_vals = entries.values
    stop_vals = stop_level.values

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            if close_vals[i] < entry_stop or bars_in_pos >= hold_max:
                exits.iloc[i] = True
                in_pos = False
                bars_in_pos = 0
                entry_stop = np.nan
            if entries_vals[i] and not in_pos:
                in_pos = True
                bars_in_pos = 0
                entry_stop = stop_vals[i]
        else:
            if entries_vals[i]:
                in_pos = True
                bars_in_pos = 0
                entry_stop = stop_vals[i]

    return entries, exits