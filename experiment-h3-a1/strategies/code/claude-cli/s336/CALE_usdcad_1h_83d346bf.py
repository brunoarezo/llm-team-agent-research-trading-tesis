import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dow_choice": (0, 4, "int"),
    "mom_len": (3, 30, "int"),
    "atr_len": (5, 40, "int"),
    "hold_bars": (4, 20, "int"),
    "tp_atr": (0.5, 4.0, "float"),
}

_DOW_SETS = {
    0: {1},          # martes
    1: {2},          # miercoles
    2: {1, 2},       # martes, miercoles
    3: {3},          # jueves
    4: {2, 3},       # miercoles, jueves
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, dow_choice, mom_len, atr_len, hold_bars, tp_atr):
    mom_len = int(mom_len)
    atr_len = int(atr_len)

    mom_ret = df["close"].pct_change(mom_len)

    tr = _true_range(df)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    atr_pct80 = atr.rolling(250, min_periods=atr_len).quantile(0.80)

    dow = df.index.dayofweek
    dow_series = pd.Series(dow, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["mom_ret"] = mom_ret
    out["atr"] = atr
    out["atr_pct80"] = atr_pct80
    out["dow"] = dow_series
    return out


def generate_signals(df, dow_choice, mom_len, atr_len, hold_bars, tp_atr):
    dow_choice = int(round(dow_choice))
    dow_choice = min(max(dow_choice, 0), 4)
    hold_bars = int(hold_bars)

    ind = indicators(df, dow_choice, mom_len, atr_len, hold_bars, tp_atr)

    target_days = _DOW_SETS[dow_choice]
    dow = ind["dow"]

    is_target_day = dow.isin(target_days)
    prev_dow = dow.shift(1)
    is_first_bar_of_day = dow != prev_dow
    is_first_bar_of_day.iloc[0] = True

    mom_negative = ind["mom_ret"] < 0
    vol_ok = ind["atr"] < ind["atr_pct80"]

    entries = is_target_day & is_first_bar_of_day & mom_negative & vol_ok
    entries = entries.fillna(False)

    n = len(df)
    close = df["close"].values
    atr_vals = ind["atr"].values
    entries_arr = entries.values

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_now = False

            if bars_held >= hold_bars:
                exit_now = True
            elif not np.isnan(entry_atr) and entry_atr > 0:
                move = close[i] - entry_price
                if move >= tp_atr * entry_atr:
                    exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_price = close[i]
            entry_atr = atr_vals[i]

    if in_position and n > 0:
        exits_arr[n - 1] = True

    exits = pd.Series(exits_arr, index=df.index)
    entries = pd.Series(entries_arr, index=df.index)

    return entries, exits