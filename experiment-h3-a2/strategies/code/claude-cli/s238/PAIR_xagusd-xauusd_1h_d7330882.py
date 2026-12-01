import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ret": (2, 24, "int"),
    "beta": (0.4, 1.6, "float"),
    "lookback": (30, 300, "int"),
    "k": (1.0, 3.5, "float"),
    "hold_max": (3, 60, "int"),
}


def indicators(df_a, df_b, n_ret, beta, lookback, k, hold_max):
    # df_a = xagusd, df_b = xauusd (orden fijado por el motor)
    log_close_a = np.log(df_a["close"])
    log_close_b = np.log(df_b["close"])

    r_ag = log_close_a - log_close_a.shift(n_ret)
    r_au = log_close_b - log_close_b.shift(n_ret)

    d = r_ag - beta * r_au

    min_periods = max(2, lookback // 2)
    d_std = d.rolling(window=lookback, min_periods=min_periods).std(ddof=0)

    dd = d / d_std

    out = pd.DataFrame(index=df_a.index)
    out["r_ag"] = r_ag
    out["r_au"] = r_au
    out["d"] = d
    out["d_std"] = d_std
    out["dd"] = dd
    return out


def generate_signals(df_a, df_b, n_ret, beta, lookback, k, hold_max):
    ind = indicators(df_a, df_b, n_ret, beta, lookback, k, hold_max)
    dd = ind["dd"]

    n = len(dd)
    entries_long = pd.Series(False, index=dd.index)
    exits_long = pd.Series(False, index=dd.index)
    entries_short = pd.Series(False, index=dd.index)
    exits_short = pd.Series(False, index=dd.index)

    dd_vals = dd.to_numpy()

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0
    prev_dd = np.nan

    for i in range(n):
        cur_dd = dd_vals[i]
        valid = not math.isnan(cur_dd)

        do_exit_long = False
        do_exit_short = False
        do_enter_long = False
        do_enter_short = False

        if position == 1:
            bars_in_pos += 1
            crossed_up = valid and not math.isnan(prev_dd) and prev_dd < 0.0 and cur_dd >= 0.0
            if crossed_up or bars_in_pos >= hold_max:
                do_exit_long = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            crossed_down = valid and not math.isnan(prev_dd) and prev_dd > 0.0 and cur_dd <= 0.0
            if crossed_down or bars_in_pos >= hold_max:
                do_exit_short = True
                position = 0
                bars_in_pos = 0

        if position == 0 and valid:
            if cur_dd < -k:
                do_enter_long = True
                position = 1
                bars_in_pos = 0
            elif cur_dd > k:
                do_enter_short = True
                position = -1
                bars_in_pos = 0

        entries_long.iloc[i] = do_enter_long
        exits_long.iloc[i] = do_exit_long
        entries_short.iloc[i] = do_enter_short
        exits_short.iloc[i] = do_exit_short

        if valid:
            prev_dd = cur_dd

    return entries_long, exits_long, entries_short, exits_short