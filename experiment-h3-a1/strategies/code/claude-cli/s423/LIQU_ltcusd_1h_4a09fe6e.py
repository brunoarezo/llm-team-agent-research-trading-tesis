import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_atr": (1.0, 4.0, "float"),
    "vol_mult": (1.0, 4.0, "float"),
    "atr_len": (10, 60, "int"),
    "target_atr": (0.3, 2.0, "float"),
    "hold_bars": (4, 30, "int"),
}


def indicators(df, drop_atr, vol_mult, atr_len, target_atr, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    atr_frac = atr / close

    ret_3 = close.pct_change(3)

    vol_mean_48 = volume.rolling(48, min_periods=48).mean()
    vol_ratio = volume / vol_mean_48

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_frac"] = atr_frac
    out["ret_3"] = ret_3
    out["vol_ratio"] = vol_ratio
    out["drop_threshold"] = -drop_atr * atr_frac
    out["vol_threshold"] = vol_mult
    return out


def generate_signals(df, drop_atr, vol_mult, atr_len, target_atr, hold_bars):
    ind = indicators(df, drop_atr, vol_mult, atr_len, target_atr, hold_bars)
    close = df["close"]

    ret_3 = ind["ret_3"]
    drop_threshold = ind["drop_threshold"]
    vol_ratio = ind["vol_ratio"]

    raw_entry = (ret_3 < drop_threshold) & (vol_ratio > vol_mult)
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    atr = ind["atr"]

    in_position = False
    entry_price = np.nan
    bars_in_trade = 0
    entry_atr = np.nan

    close_vals = close.values
    atr_vals = atr.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            target_price = entry_price + target_atr * entry_atr
            hit_target = (
                not np.isnan(target_price) and close_vals[i] > target_price
            )
            time_out = bars_in_trade >= hold_bars
            if hit_target or time_out:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0
        else:
            if raw_entry_vals[i] and not np.isnan(atr_vals[i]):
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                bars_in_trade = 0

    return entries, exits