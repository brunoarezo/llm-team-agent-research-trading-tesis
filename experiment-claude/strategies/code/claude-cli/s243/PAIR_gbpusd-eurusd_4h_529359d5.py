import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "lookback_vol": (10, 100, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, lookback, lookback_vol, z_entry, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    spread_mean = spread.rolling(window=lookback, min_periods=lookback).mean()
    spread_std = spread.rolling(window=lookback, min_periods=lookback).std()

    z = (spread - spread_mean) / spread_std

    spread_diff = spread.diff()
    realized_vol = spread_diff.rolling(window=lookback_vol, min_periods=lookback_vol).std()
    realized_vol_median = realized_vol.rolling(window=lookback, min_periods=lookback).median()

    calm_regime = realized_vol < realized_vol_median

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    out["realized_vol"] = realized_vol
    out["realized_vol_median"] = realized_vol_median
    out["calm_regime"] = calm_regime

    return out


def generate_signals(df_a, df_b, lookback, lookback_vol, z_entry, hold_max):
    ind = indicators(df_a, df_b, lookback, lookback_vol, z_entry, hold_max)

    z = ind["z"]
    calm = ind["calm_regime"].fillna(False)

    valid = z.notna() & ind["realized_vol"].notna() & ind["realized_vol_median"].notna()

    cheap = (z < -z_entry) & calm & valid
    expensive = (z > z_entry) & calm & valid

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.values
    cheap_vals = cheap.values
    expensive_vals = expensive.values
    valid_vals = valid.values

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_held = 0
    prev_z = np.nan

    for i in range(n):
        zi = z_vals[i]
        has_z = valid_vals[i] and not math.isnan(zi) if not np.isnan(zi) else False
        has_z = (not np.isnan(zi))

        if position == 0:
            if has_z and cheap_vals[i]:
                entries_long[idx[i]] = True
                position = 1
                bars_held = 0
            elif has_z and expensive_vals[i]:
                entries_short[idx[i]] = True
                position = -1
                bars_held = 0
        elif position == 1:
            bars_held += 1
            crossed_mean = False
            if has_z and not np.isnan(prev_z):
                if (prev_z < 0 and zi >= 0):
                    crossed_mean = True
            if crossed_mean or bars_held >= hold_max:
                exits_long[idx[i]] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            crossed_mean = False
            if has_z and not np.isnan(prev_z):
                if (prev_z > 0 and zi <= 0):
                    crossed_mean = True
            if crossed_mean or bars_held >= hold_max:
                exits_short[idx[i]] = True
                position = 0
                bars_held = 0

        if has_z:
            prev_z = zi

    return entries_long, exits_long, entries_short, exits_short