import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (1, 3, "int"),
    "pre_n": (2, 12, "int"),
    "hold_bars": (2, 18, "int"),
    "tp_atr": (0.5, 4.0, "float"),
    "atr_n": (5, 30, "int"),
}


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, dia_entrada, pre_n, hold_bars, tp_atr, atr_n):
    close = df["close"]

    dow = pd.Series(df.index.dayofweek, index=df.index)

    pre_ret = close.pct_change(pre_n)

    atr = _atr(df, atr_n)

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["pre_ret"] = pre_ret
    out["atr"] = atr
    out["is_target_day"] = (dow == dia_entrada).astype(int)
    out["pre_ret_negative"] = (pre_ret < 0).astype(int)
    return out


def generate_signals(df, dia_entrada, pre_n, hold_bars, tp_atr, atr_n):
    close = df["close"]
    n = len(df)

    ind = indicators(df, dia_entrada, pre_n, hold_bars, tp_atr, atr_n)
    is_target_day = ind["is_target_day"].astype(bool)
    pre_ret_negative = ind["pre_ret_negative"].astype(bool)
    atr = ind["atr"]

    valid = pre_ret_negative.notna() & atr.notna()
    entry_cond = (is_target_day & pre_ret_negative & valid).to_numpy()

    close_vals = close.to_numpy()
    atr_vals = atr.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0
    entry_price = np.nan
    tp_level = np.nan

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            reached_hold = bars_in_pos >= hold_bars
            reached_tp = (not np.isnan(tp_level)) and (close_vals[i] >= tp_level)
            if reached_hold or reached_tp:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
                entry_price = np.nan
                tp_level = np.nan
            continue

        if entry_cond[i]:
            entries[i] = True
            in_position = True
            bars_in_pos = 0
            entry_price = close_vals[i]
            a = atr_vals[i]
            if not np.isnan(a):
                tp_level = entry_price + tp_atr * a
            else:
                tp_level = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s