import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_len": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "band_mult": (1.5, 4.0, "float"),
}


def _ratio_and_stats(df_a, df_b, z_len, band_mult):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    ratio = close_a / close_b

    sma = ratio.rolling(window=z_len, min_periods=z_len).mean()
    std = ratio.rolling(window=z_len, min_periods=z_len).std()

    long_len = max(int(round(3 * z_len)), z_len + 1)
    long_sma = ratio.rolling(window=long_len, min_periods=long_len).mean()
    long_std = ratio.rolling(window=long_len, min_periods=long_len).std()

    z = (ratio - sma) / std.replace(0.0, np.nan)

    band_dev = (ratio - long_sma).abs()
    band_limit = band_mult * long_std
    stationary = (std > 0) & band_dev.notna() & band_limit.notna() & (band_dev <= band_limit)

    out = pd.DataFrame(index=idx)
    out["ratio"] = ratio
    out["sma"] = sma
    out["std"] = std
    out["z"] = z
    out["long_sma"] = long_sma
    out["long_std"] = long_std
    out["band_dev"] = band_dev
    out["band_limit"] = band_limit
    out["stationary"] = stationary

    return out


def indicators(df_a, df_b, z_len, z_entry, z_exit, z_stop, band_mult):
    return _ratio_and_stats(df_a, df_b, z_len, band_mult)


def generate_signals(df_a, df_b, z_len, z_entry, z_exit, z_stop, band_mult):
    ind = _ratio_and_stats(df_a, df_b, z_len, band_mult)

    z = ind["z"]
    stationary = ind["stationary"]

    z_prev = z.shift(1)
    stationary_prev = stationary.shift(1).fillna(False)

    valid = z_prev.notna() & stationary_prev

    entries_long = valid & (z_prev <= -z_entry)
    entries_short = valid & (z_prev >= z_entry)

    z_abs_prev = z_prev.abs()
    exits_long = z_prev.notna() & ((z_abs_prev <= z_exit) | (z_abs_prev >= z_stop))
    exits_short = exits_long.copy()

    entries_long = entries_long.fillna(False)
    entries_short = entries_short.fillna(False)
    exits_long = exits_long.fillna(False)
    exits_short = exits_short.fillna(False)

    conflict = entries_long & entries_short
    entries_long = entries_long & ~conflict
    entries_short = entries_short & ~conflict

    return entries_long, exits_long, entries_short, exits_short