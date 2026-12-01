import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (2, 10, "int"),
    "z_win": (10, 100, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "amp_min": (0.0005, 0.01, "float"),
}


def indicators(df_a, df_b, k, z_win, z_entry, z_exit, amp_min):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r1 = log_a - log_a.shift(k)
    r2 = log_b - log_b.shift(k)
    d = r1 - r2

    mean_d = d.rolling(z_win, min_periods=z_win).mean()
    std_d = d.rolling(z_win, min_periods=z_win).std(ddof=0)
    std_d_safe = std_d.replace(0.0, np.nan)

    z = (d - mean_d) / std_d_safe
    amp = d.abs()

    out = pd.DataFrame(
        {
            "r1": r1,
            "r2": r2,
            "d": d,
            "mean_d": mean_d,
            "std_d": std_d,
            "z": z,
            "amp": amp,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, k, z_win, z_entry, z_exit, amp_min):
    ind = indicators(df_a, df_b, k, z_win, z_entry, z_exit, amp_min)
    idx = ind.index
    n = len(ind)

    z_arr = ind["z"].to_numpy()
    amp_arr = ind["amp"].to_numpy()

    hold_max = max(6, int(round(z_win / 3)))

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0
    bars_held = 0

    for t in range(n):
        z_t = z_arr[t]
        amp_t = amp_arr[t]

        if np.isnan(z_t) or np.isnan(amp_t):
            continue

        if position != 0:
            bars_held += 1
            do_exit = (abs(z_t) <= z_exit) or (bars_held >= hold_max)
            if do_exit:
                if position == 1:
                    exits_long[t] = True
                else:
                    exits_short[t] = True
                position = 0
                bars_held = 0
                continue

        if position == 0:
            long_cond = (z_t <= -z_entry) and (amp_t >= amp_min)
            short_cond = (z_t >= z_entry) and (amp_t >= amp_min)

            if long_cond and not short_cond:
                entries_long[t] = True
                position = 1
                bars_held = 0
            elif short_cond and not long_cond:
                entries_short[t] = True
                position = -1
                bars_held = 0

    return (
        pd.Series(entries_long, index=idx, name="entries_long"),
        pd.Series(exits_long, index=idx, name="exits_long"),
        pd.Series(entries_short, index=idx, name="entries_short"),
        pd.Series(exits_short, index=idx, name="exits_short"),
    )