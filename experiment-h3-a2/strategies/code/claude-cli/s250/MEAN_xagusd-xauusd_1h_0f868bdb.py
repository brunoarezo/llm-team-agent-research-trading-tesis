import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "exit_frac": (0.2, 0.8, "float"),
    "hold_max": (3, 48, "int"),
}


def _rolling_beta(ret_ag, ret_au, vol_n):
    mean_ag = ret_ag.rolling(vol_n).mean()
    mean_au = ret_au.rolling(vol_n).mean()
    cov = (ret_ag * ret_au).rolling(vol_n).mean() - mean_ag * mean_au
    var_au = (ret_au * ret_au).rolling(vol_n).mean() - mean_au * mean_au
    beta = cov / var_au.replace(0.0, np.nan)
    return beta


def indicators(df_a, df_b, vol_n, z_entry, exit_frac, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_ag = np.log(close_a / close_a.shift(1))
    ret_au = np.log(close_b / close_b.shift(1))

    beta = _rolling_beta(ret_ag, ret_au, vol_n)

    excess = ret_ag - beta * ret_au
    excess_std = excess.rolling(vol_n).std()
    excess_z = excess / excess_std.replace(0.0, np.nan)

    excess_sum2 = excess + excess.shift(1)

    out = pd.DataFrame(index=df_a.index)
    out["ret_ag"] = ret_ag
    out["ret_au"] = ret_au
    out["beta"] = beta
    out["excess"] = excess
    out["excess_std"] = excess_std
    out["excess_z"] = excess_z
    out["excess_sum2"] = excess_sum2
    return out


def generate_signals(df_a, df_b, vol_n, z_entry, exit_frac, hold_max):
    ind = indicators(df_a, df_b, vol_n, z_entry, exit_frac, hold_max)
    excess = ind["excess"]
    excess_z = ind["excess_z"]
    excess_sum2 = ind["excess_sum2"]

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    valid = excess_z.notna() & excess_sum2.notna() & excess.notna()

    raw_long_entry = valid & (excess_z < -z_entry) & (excess_sum2 < 0.0)
    raw_short_entry = valid & (excess_z > z_entry) & (excess_sum2 > 0.0)

    excess_vals = excess.to_numpy()
    long_cond = raw_long_entry.to_numpy()
    short_cond = raw_short_entry.to_numpy()

    entries_long_arr = np.zeros(n, dtype=bool)
    exits_long_arr = np.zeros(n, dtype=bool)
    entries_short_arr = np.zeros(n, dtype=bool)
    exits_short_arr = np.zeros(n, dtype=bool)

    state = 0  # 0 flat, 1 long spread, -1 short spread
    entry_excess = 0.0
    bars_in_pos = 0

    for i in range(n):
        exc = excess_vals[i]
        exc_is_nan = np.isnan(exc) if exc is not None else True

        if state == 1:
            bars_in_pos += 1
            do_exit = False
            if not exc_is_nan and entry_excess != 0.0:
                cum_excess = exc - entry_excess
                recovered = -cum_excess / (-entry_excess)
                if recovered >= exit_frac:
                    do_exit = True
            if bars_in_pos >= hold_max:
                do_exit = True
            if do_exit:
                exits_long_arr[i] = True
                state = 0
                bars_in_pos = 0
        elif state == -1:
            bars_in_pos += 1
            do_exit = False
            if not exc_is_nan and entry_excess != 0.0:
                cum_excess = exc - entry_excess
                recovered = cum_excess / entry_excess
                if recovered >= exit_frac:
                    do_exit = True
            if bars_in_pos >= hold_max:
                do_exit = True
            if do_exit:
                exits_short_arr[i] = True
                state = 0
                bars_in_pos = 0

        if state == 0:
            if long_cond[i]:
                entries_long_arr[i] = True
                state = 1
                entry_excess = exc
                bars_in_pos = 0
            elif short_cond[i]:
                entries_short_arr[i] = True
                state = -1
                entry_excess = exc
                bars_in_pos = 0

    entries_long = pd.Series(entries_long_arr, index=idx)
    exits_long = pd.Series(exits_long_arr, index=idx)
    entries_short = pd.Series(entries_short_arr, index=idx)
    exits_short = pd.Series(exits_short_arr, index=idx)

    return entries_long, exits_long, entries_short, exits_short