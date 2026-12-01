import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (3, 20, "int"),
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "leg_ratio": (1.2, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _log_returns(df, lookback):
    log_close = np.log(df["close"])
    return log_close - log_close.shift(lookback)


def indicators(df_a, df_b, lookback, z_window, z_entry, leg_ratio, hold_max):
    ret_a = _log_returns(df_a, lookback)
    ret_b = _log_returns(df_b, lookback)

    d = ret_a - ret_b

    mean_d = d.rolling(z_window).mean()
    std_d = d.rolling(z_window).std()

    z = (d - mean_d) / std_d.replace(0.0, np.nan)

    abs_ret_a = ret_a.abs()
    abs_ret_b = ret_b.abs()

    # única pata que se mueve: usdchf dispara (para lado barato)
    # y usdcad dispara (para lado caro)
    single_leg_b = abs_ret_b > (leg_ratio * abs_ret_a)
    single_leg_a = abs_ret_a > (leg_ratio * abs_ret_b)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["d"] = d
    out["mean_d"] = mean_d
    out["std_d"] = std_d
    out["z"] = z
    out["single_leg_b"] = single_leg_b
    out["single_leg_a"] = single_leg_a

    return out


def generate_signals(df_a, df_b, lookback, z_window, z_entry, leg_ratio, hold_max):
    ind = indicators(df_a, df_b, lookback, z_window, z_entry, leg_ratio, hold_max)

    z = ind["z"]
    single_leg_b = ind["single_leg_b"]
    single_leg_a = ind["single_leg_a"]

    valid = z.notna()

    cheap = valid & (z < -z_entry) & single_leg_b
    expensive = valid & (z > z_entry) & single_leg_a

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    z_vals = z.values
    cheap_vals = cheap.values
    expensive_vals = expensive.values
    valid_vals = valid.values

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if position == 0:
            if cheap_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif expensive_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            z_i = z_vals[i]
            crossed_zero = valid_vals[i] and not np.isnan(z_i) and z_i >= 0
            timed_out = bars_in_pos >= hold_max
            if crossed_zero or timed_out:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            z_i = z_vals[i]
            crossed_zero = valid_vals[i] and not np.isnan(z_i) and z_i <= 0
            timed_out = bars_in_pos >= hold_max
            if crossed_zero or timed_out:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short