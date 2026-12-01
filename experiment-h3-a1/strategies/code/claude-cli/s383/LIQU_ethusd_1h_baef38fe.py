import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_len": (10, 50, "int"),
    "k_z": (1.0, 4.0, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "hold_bars": (3, 48, "int"),
    "k_stop": (1.0, 4.0, "float"),
}


def indicators(df, vol_len, k_z, vol_mult, hold_bars, k_stop):
    close = df["close"]
    volume = df["volume"]

    log_ret = np.log(close / close.shift(1))

    vol = log_ret.rolling(window=vol_len, min_periods=vol_len).std()
    vol_safe = vol.replace(0, np.nan)

    z = log_ret / vol_safe

    avg_volume = volume.rolling(window=vol_len, min_periods=vol_len).mean()
    volume_ratio = volume / avg_volume

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["vol"] = vol
    out["z"] = z
    out["avg_volume"] = avg_volume
    out["volume_ratio"] = volume_ratio

    return out


def generate_signals(df, vol_len, k_z, vol_mult, hold_bars, k_stop):
    ind = indicators(df, vol_len, k_z, vol_mult, hold_bars, k_stop)
    close = df["close"]

    z = ind["z"]
    vol = ind["vol"]
    volume_ratio = ind["volume_ratio"]

    valid = z.notna() & vol.notna() & volume_ratio.notna()

    entry_cond = valid & (z < -k_z) & (volume_ratio > vol_mult)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_vol = np.nan

    close_vals = close.values
    entry_cond_vals = entry_cond.values

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                entry_vol = vol.iloc[i]
        else:
            bars_held = i - entry_idx
            cum_log_ret = np.log(close_vals[i] / entry_price)

            take_profit = (not np.isnan(entry_vol)) and (
                cum_log_ret > 0.5 * k_z * entry_vol
            )
            time_stop = bars_held >= hold_bars
            price_stop = (not np.isnan(entry_vol)) and (
                close_vals[i] < entry_price * np.exp(-k_stop * entry_vol)
            )

            if take_profit or time_stop or price_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_vol = np.nan

    return entries, exits