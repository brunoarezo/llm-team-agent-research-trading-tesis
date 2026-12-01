import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "hold_bars": (12, 96, "int"),
    "vol_n": (10, 60, "int"),
    "vol_mult": (1.0, 3.0, "float"),
}


def indicators(df, entry_hour, hold_bars, vol_n, vol_mult):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    realized_vol = log_ret.rolling(vol_n).std()
    vol_median_200 = realized_vol.rolling(200).median()

    is_wednesday = pd.Series(df.index.dayofweek == 2, index=df.index)
    is_entry_hour = pd.Series(df.index.hour == entry_hour, index=df.index)

    vol_ok = realized_vol <= (vol_mult * vol_median_200)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_vol"] = realized_vol
    out["vol_median_200"] = vol_median_200
    out["vol_ok"] = vol_ok.astype(float)
    out["is_wednesday"] = is_wednesday.astype(float)
    out["is_entry_hour"] = is_entry_hour.astype(float)

    return out


def generate_signals(df, entry_hour, hold_bars, vol_n, vol_mult):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    realized_vol = log_ret.rolling(vol_n).std()
    vol_median_200 = realized_vol.rolling(200).median()
    vol_ok = realized_vol <= (vol_mult * vol_median_200)

    is_wednesday = df.index.dayofweek == 2
    is_entry_hour = df.index.hour == entry_hour

    entries = pd.Series(is_wednesday & is_entry_hour, index=df.index) & vol_ok.fillna(False)
    entries = entries.fillna(False)

    entry_positions = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)
    n = len(df)
    for pos in entry_positions:
        exit_pos = pos + hold_bars
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits