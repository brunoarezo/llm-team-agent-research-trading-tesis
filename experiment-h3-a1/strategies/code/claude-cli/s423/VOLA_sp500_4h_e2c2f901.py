import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (8, 30, "int"),
    "spike_len": (10, 30, "int"),
    "ref_window": (120, 300, "int"),
    "spike_mult": (1.3, 2.0, "float"),
    "drop_frac": (0.6, 0.8, "float"),
}

EXIT_FRAC = 0.5
REENTRY_FRAC = 1.0
TREND_WINDOW = 100
HOLD_MAX = 20


def indicators(df, vol_window, spike_len, ref_window, spike_mult, drop_frac):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    rv = log_ret.rolling(vol_window).std()
    rv_max = rv.rolling(spike_len).max()
    rv_ref_median = rv.rolling(ref_window).median()

    sma_trend = close.rolling(TREND_WINDOW).mean()

    tension = rv_max > (spike_mult * rv_ref_median)
    normalizing = (rv < (drop_frac * rv_max)) & (rv < rv.shift(1))

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["rv"] = rv
    out["rv_max"] = rv_max
    out["rv_ref_median"] = rv_ref_median
    out["sma_trend"] = sma_trend
    out["tension"] = tension.astype(float)
    out["normalizing"] = normalizing.astype(float)
    return out


def generate_signals(df, vol_window, spike_len, ref_window, spike_mult, drop_frac):
    close = df["close"]
    ind = indicators(df, vol_window, spike_len, ref_window, spike_mult, drop_frac)

    rv = ind["rv"]
    rv_max = ind["rv_max"]
    sma_trend = ind["sma_trend"]
    tension = ind["tension"].astype(bool)
    normalizing = ind["normalizing"].astype(bool)
    above_trend = close > sma_trend

    entry_cond = tension & normalizing & above_trend
    entry_cond = entry_cond.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_rv_max = np.nan
    bars_held = 0

    rv_vals = rv.values
    rv_max_vals = rv_max.values
    close_vals = close.values
    sma_vals = sma_trend.values
    entry_cond_vals = entry_cond.values

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_rv_max = rv_max_vals[i]
                bars_held = 0
        else:
            bars_held += 1
            cur_rv = rv_vals[i]
            cur_close = close_vals[i]
            cur_sma = sma_vals[i]

            exhausted = (not np.isnan(cur_rv)) and (not np.isnan(entry_rv_max)) and (cur_rv < EXIT_FRAC * entry_rv_max)
            reentry_deleverage = (not np.isnan(cur_rv)) and (not np.isnan(entry_rv_max)) and (cur_rv > REENTRY_FRAC * entry_rv_max)
            trend_break = (not np.isnan(cur_sma)) and (cur_close < cur_sma)
            time_stop = bars_held >= HOLD_MAX

            if exhausted or reentry_deleverage or trend_break or time_stop:
                exits.iloc[i] = True
                in_position = False
                entry_rv_max = np.nan
                bars_held = 0

    return entries, exits