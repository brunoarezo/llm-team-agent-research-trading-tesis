import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (40, 320, "int"),
    "z_in": (1.2, 2.8, "float"),
    "z_out": (0.0, 0.7, "float"),
    "z_stop": (3.2, 5.5, "float"),
    "sd_cap": (1.1, 2.2, "float"),
}


def _compute_z(df_a, df_b, lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    mu = spread.rolling(lookback, min_periods=lookback).mean().shift(1)
    sd = spread.rolling(lookback, min_periods=lookback).std().shift(1)

    z = (spread - mu) / sd

    sd_hist_window = 4 * lookback
    sd_median = sd.rolling(sd_hist_window, min_periods=sd_hist_window).median()

    return spread, mu, sd, z, sd_median


def indicators(df_a, df_b, lookback, z_in, z_out, z_stop, sd_cap):
    spread, mu, sd, z, sd_median = _compute_z(df_a, df_b, lookback)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mu"] = mu
    out["sd"] = sd
    out["z"] = z
    out["sd_median"] = sd_median
    out["regime_stable"] = sd <= (sd_cap * sd_median)
    return out


def generate_signals(df_a, df_b, lookback, z_in, z_out, z_stop, sd_cap):
    spread, mu, sd, z, sd_median = _compute_z(df_a, df_b, lookback)

    regime_stable = sd <= (sd_cap * sd_median)
    valid = z.notna() & sd_median.notna() & regime_stable

    cheap = valid & (z <= -z_in)
    expensive = valid & (z >= z_in)

    entries_long = cheap.fillna(False)
    entries_short = expensive.fillna(False)

    # Ensure mutual exclusivity (cannot both be true given opposite thresholds,
    # but guard explicitly in case z_in == 0 edge case).
    overlap = entries_long & entries_short
    entries_long = entries_long & ~overlap
    entries_short = entries_short & ~overlap

    abs_z = z.abs()
    exit_condition = (abs_z <= z_out) | (abs_z >= z_stop)
    exit_condition = exit_condition.fillna(False)

    exits_long = exit_condition.copy()
    exits_short = exit_condition.copy()

    exits_long = exits_long & ~entries_long
    exits_short = exits_short & ~entries_short

    return entries_long, exits_long, entries_short, exits_short