import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dow": (0, 4, "int"),
    "hora_in": (6, 16, "int"),
    "hora_out": (7, 20, "int"),
    "ret_n": (2, 12, "int"),
    "tp_atr": (0.5, 4.0, "float"),
}


def _atr(df, period):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def indicators(df, dow, hora_in, hora_out, ret_n, tp_atr):
    close = df["close"]
    idx = df.index

    weekday = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    ret_window = close.pct_change(ret_n)
    atr20 = _atr(df, 20)

    is_dow = (weekday == dow)
    is_hin = (hour == hora_in)
    is_hout = (hour == hora_out)

    out = pd.DataFrame(index=idx)
    out["weekday"] = weekday
    out["hour"] = hour
    out["ret_window"] = ret_window
    out["atr20"] = atr20
    out["is_entry_slot"] = is_dow & is_hin
    out["is_exit_slot"] = is_dow & is_hout
    return out


def generate_signals(df, dow, hora_in, hora_out, ret_n, tp_atr):
    close = df["close"]
    idx = df.index

    weekday = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    ret_window = close.pct_change(ret_n)
    atr20 = _atr(df, 20)

    entry_slot = (weekday == dow) & (hour == hora_in)
    exit_slot = (weekday == dow) & (hour == hora_out)

    entries = entry_slot & (ret_window < 0) & ret_window.notna() & atr20.notna()

    entries = entries.fillna(False)

    exits = pd.Series(False, index=idx)

    n = len(idx)
    entry_price = np.nan
    entry_atr = np.nan
    in_position = False

    entries_arr = entries.to_numpy()
    exit_slot_arr = exit_slot.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr20.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            cum_ret = close_arr[i] - entry_price
            tp_level = tp_atr * entry_atr
            if exit_slot_arr[i] or (not np.isnan(tp_level) and cum_ret >= tp_level):
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
            continue

        if entries_arr[i]:
            in_position = True
            entry_price = close_arr[i]
            entry_atr = atr_arr[i]

    exits = pd.Series(exits_arr, index=idx)

    return entries, exits