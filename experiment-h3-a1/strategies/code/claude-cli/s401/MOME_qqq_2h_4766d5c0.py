import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mom_window": (10, 80, "int"),
    "vol_window": (5, 40, "int"),
    "hold_bars": (5, 50, "int"),
    "vol_mult": (1.1, 2.5, "float"),
}


def indicators(df, mom_window, vol_window, hold_bars, vol_mult):
    close = df["close"]

    sma = close.rolling(mom_window).mean()
    cum_ret = close / close.shift(mom_window) - 1.0

    ret = close.pct_change()
    vol_now = ret.rolling(vol_window).std()
    vol_prev = vol_now.shift(vol_window)

    vol_compressing = (vol_now < vol_prev).astype(float)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["cum_ret"] = cum_ret
    out["vol_now"] = vol_now
    out["vol_prev"] = vol_prev
    out["vol_compressing"] = vol_compressing
    out["above_sma"] = (close > sma).astype(float)

    return out


def generate_signals(df, mom_window, vol_window, hold_bars, vol_mult):
    close = df["close"]
    ind = indicators(df, mom_window, vol_window, hold_bars, vol_mult)

    above_sma = close > ind["sma"]
    positive_mom = ind["cum_ret"] > 0
    vol_compressing = ind["vol_now"] < ind["vol_prev"]

    raw_entry = above_sma & positive_mom & vol_compressing
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    vol_now = ind["vol_now"].to_numpy()
    sma_arr = ind["sma"].to_numpy()
    close_arr = close.to_numpy()
    raw_entry_arr = raw_entry.to_numpy()

    in_position = False
    bars_in_trade = 0
    entry_vol = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1

            broke_sma = (not np.isnan(close_arr[i]) and not np.isnan(sma_arr[i])
                         and close_arr[i] < sma_arr[i])
            time_exit = bars_in_trade >= hold_bars
            vol_expanded = (not np.isnan(vol_now[i]) and not np.isnan(entry_vol)
                            and vol_now[i] > vol_mult * entry_vol)

            if broke_sma or time_exit or vol_expanded:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                entry_vol = np.nan
        else:
            if i > 0 and raw_entry_arr[i - 1]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                entry_vol = vol_now[i - 1] if i - 1 >= 0 else np.nan

    return entries, exits