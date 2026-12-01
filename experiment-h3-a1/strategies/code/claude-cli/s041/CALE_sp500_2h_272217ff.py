import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dow_ent": (0, 4, "int"),
    "n_filt": (10, 60, "int"),
    "hold_bars": (3, 15, "int"),
}


def indicators(df, dow_ent, n_filt, hold_bars):
    close = df["close"]
    sma = close.rolling(window=n_filt, min_periods=n_filt).mean()

    dow = df.index.to_series().dt.dayofweek
    date_norm = df.index.to_series().dt.normalize()
    is_new_day = date_norm.ne(date_norm.shift(1))
    is_first_bar_of_target_dow = is_new_day & (dow == dow_ent)

    out = pd.DataFrame(index=df.index)
    out["sma_filt"] = sma
    out["close_prev"] = close.shift(1)
    out["dow"] = dow
    out["is_first_bar_target_dow"] = is_first_bar_of_target_dow.astype(int)
    out["trend_ok"] = (close.shift(1) > sma.shift(1)).astype(int)
    return out


def generate_signals(df, dow_ent, n_filt, hold_bars):
    close = df["close"]
    sma = close.rolling(window=n_filt, min_periods=n_filt).mean()

    dow = df.index.to_series().dt.dayofweek
    date_norm = df.index.to_series().dt.normalize()
    is_new_day = date_norm.ne(date_norm.shift(1))
    is_first_bar_of_target_dow = is_new_day & (dow == dow_ent)

    close_prev = close.shift(1)
    sma_prev = sma.shift(1)
    trend_ok = close_prev > sma_prev

    entries_raw = is_first_bar_of_target_dow & trend_ok
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries_raw.to_numpy()
    close_arr = close.to_numpy()
    sma_arr = sma.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            trend_broken = not np.isnan(sma_arr[i]) and close_arr[i] < sma_arr[i]
            if bars_in_trade >= hold_bars or trend_broken:
                exits_out[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits