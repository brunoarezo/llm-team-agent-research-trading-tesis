import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_semana": (0, 4, "int"),
    "ma_n": (5, 60, "int"),
    "hold_bars": (2, 30, "int"),
    "confirm_bars": (1, 5, "int"),
}


def indicators(df, dia_semana, ma_n, hold_bars, confirm_bars):
    ma = df["close"].rolling(window=ma_n, min_periods=ma_n).mean()
    dow = df.index.dayofweek.to_series(index=df.index)
    target_day = (dow == int(round(dia_semana))).astype(int)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["dow"] = dow
    out["is_target_day"] = target_day
    out["close_above_ma"] = (df["close"] > ma).astype(int)
    return out


def generate_signals(df, dia_semana, ma_n, hold_bars, confirm_bars):
    close = df["close"]
    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    dow = pd.Series(df.index.dayofweek, index=df.index)

    target_day = (dow == int(round(dia_semana)))
    above_ma = close > ma

    is_first_bar_of_day = target_day & (~target_day.shift(1).fillna(False).astype(bool)
                                         | (dow.shift(1) != dow))

    raw_entry = is_first_bar_of_day & above_ma

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    confirm = max(1, int(round(confirm_bars)))
    hold = max(1, int(round(hold_bars)))

    in_position = False
    entry_idx = -1
    confirm_count = 0
    pending_confirm = False

    positions = np.arange(n)
    raw_entry_arr = raw_entry.values
    above_ma_arr = above_ma.values

    i = 0
    while i < n:
        if not in_position:
            if raw_entry_arr[i]:
                confirm_count = 0
                pending_confirm = True
                j = i
                ok = True
                while confirm_count < confirm and j < n:
                    if not above_ma_arr[j]:
                        ok = False
                        break
                    confirm_count += 1
                    j += 1
                if ok and confirm_count >= confirm:
                    entry_bar = j - 1
                    if entry_bar < n:
                        entries.iloc[entry_bar] = True
                        in_position = True
                        entry_idx = entry_bar
                        i = entry_bar
        else:
            bars_held = i - entry_idx
            below_ma = not above_ma_arr[i]
            if bars_held >= hold or below_ma:
                if i != entry_idx:
                    exits.iloc[i] = True
                    in_position = False
        i += 1

    if in_position and entry_idx < n - 1:
        exits.iloc[n - 1] = True

    return entries, exits