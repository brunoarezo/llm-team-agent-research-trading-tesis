import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback_beta": (30, 150, "int"),
    "z_window": (10, 100, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 80, "int"),
}


def _rolling_beta(log_a, log_b, lookback_beta):
    cov = log_a.rolling(lookback_beta).cov(log_b)
    var = log_b.rolling(lookback_beta).var()
    beta = cov / var
    return beta


def indicators(df_a, df_b, lookback_beta, z_window, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    beta = _rolling_beta(log_a, log_b, lookback_beta)
    beta = beta.reindex(log_a.index)

    residual = log_a - beta * log_b

    mean = residual.rolling(z_window).mean()
    std = residual.rolling(z_window).std()
    zscore = (residual - mean) / std

    resid_diff_std = residual.diff().rolling(z_window).std()
    resid_vol_median = resid_diff_std.rolling(500, min_periods=50).median()
    vol_active = resid_diff_std > resid_vol_median

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["beta"] = beta
    out["residual"] = residual
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["resid_diff_std"] = resid_diff_std
    out["resid_vol_median"] = resid_vol_median
    out["vol_active"] = vol_active
    return out


def generate_signals(df_a, df_b, lookback_beta, z_window, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, lookback_beta, z_window, z_entry, z_exit, hold_max)
    z = ind["zscore"]
    vol_active = ind["vol_active"].fillna(False)

    valid = z.notna() & vol_active

    z_stop = 2.0 * z_entry

    long_entry_raw = valid & (z <= -z_entry) & (z.abs() < z_stop)
    short_entry_raw = valid & (z >= z_entry) & (z.abs() < z_stop)

    n = len(z)
    idx = z.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.values
    long_entry_vals = long_entry_raw.values
    short_entry_vals = short_entry_raw.values
    valid_vals = valid.values

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        has_z = valid_vals[i] or (not np.isnan(z_vals[i]) if i < len(z_vals) else False)
        z_is_nan = np.isnan(zi) if zi is not None else True

        if position == 0:
            if long_entry_vals[i] and not short_entry_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif short_entry_vals[i] and not long_entry_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            do_exit = False
            if not z_is_nan and abs(zi) <= z_exit:
                do_exit = True
            elif not z_is_nan and zi <= -z_stop:
                do_exit = True
            elif bars_in_pos >= hold_max:
                do_exit = True
            if do_exit:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            do_exit = False
            if not z_is_nan and abs(zi) <= z_exit:
                do_exit = True
            elif not z_is_nan and zi >= z_stop:
                do_exit = True
            elif bars_in_pos >= hold_max:
                do_exit = True
            if do_exit:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short