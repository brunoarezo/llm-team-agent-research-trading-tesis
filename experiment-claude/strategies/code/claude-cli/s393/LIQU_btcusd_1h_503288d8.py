import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_len": (10, 110, "int"),
    "drop_sd": (1.0, 3.5, "float"),
    "liq_len": (8, 60, "int"),
    "tick_mult": (1.2, 4.0, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, vol_len, drop_sd, liq_len, tick_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    log_ret = np.log(close / close.shift(1))
    roll_std = log_ret.rolling(vol_len, min_periods=vol_len).std()

    prev_vol_median = volume.shift(1).rolling(liq_len, min_periods=liq_len).median()
    vol_pct40 = prev_vol_median.rolling(500, min_periods=50).quantile(0.40)

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["roll_std"] = roll_std
    out["prev_vol_median"] = prev_vol_median
    out["vol_pct40"] = vol_pct40
    out["volume"] = volume
    out["close_pos"] = close_pos
    out["drop_thresh"] = -drop_sd * roll_std
    out["tick_thresh"] = tick_mult * prev_vol_median
    out["mid_price"] = (high + low) / 2
    return out


def generate_signals(df, vol_len, drop_sd, liq_len, tick_mult, hold_max):
    ind = indicators(df, vol_len, drop_sd, liq_len, tick_mult, hold_max)

    is_drop = ind["log_ret"] < ind["drop_thresh"]
    is_thin_book = ind["prev_vol_median"] < ind["vol_pct40"]
    is_tick_spike = ind["volume"] > ind["tick_thresh"]
    is_lower_third = ind["close_pos"] < 0.33

    valid = (
        ind["roll_std"].notna()
        & ind["prev_vol_median"].notna()
        & ind["vol_pct40"].notna()
        & ind["close_pos"].notna()
    )

    entries = valid & is_drop & is_thin_book & is_tick_spike & is_lower_third
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close = df["close"].values
    mid_price = ind["mid_price"].values
    entry_idx = np.where(entries.values)[0]

    in_pos = False
    pos_entry_i = -1
    pos_mid = np.nan

    entry_pos_set = set(entry_idx.tolist())

    i = 0
    while i < n:
        if not in_pos:
            if i in entry_pos_set:
                in_pos = True
                pos_entry_i = i
                pos_mid = mid_price[i]
            i += 1
            continue
        else:
            bars_held = i - pos_entry_i
            if close[i] >= pos_mid or bars_held >= hold_max:
                exits.iloc[i] = True
                in_pos = False
                pos_entry_i = -1
                pos_mid = np.nan
            i += 1

    return entries, exits