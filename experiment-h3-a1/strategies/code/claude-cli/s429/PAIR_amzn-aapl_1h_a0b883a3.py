import numpy as np
import pandas as pd

PARAM_SPACE = {
    "window": (20, 250, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "max_hold_bars": (3, 50, "int"),
}


def _align(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()
    return df_a.loc[idx], df_b.loc[idx], idx


def _session_boundaries(idx):
    # Calendar/session structure is known in advance (exchange hours are not
    # "future price information"), so marking the first/last bar of each
    # trading day from timestamps alone is not lookahead on the data series.
    day = pd.Series(idx.normalize(), index=idx)
    day_min = day.groupby(day.values).transform("min")
    day_max = day.groupby(day.values).transform("max")
    ts = pd.Series(idx, index=idx)
    first_bar = (ts.values == day_min.values)
    last_bar = (ts.values == day_max.values)
    return pd.Series(first_bar, index=idx), pd.Series(last_bar, index=idx)


def indicators(df_a, df_b, window, z_entry, z_exit, max_hold_bars):
    a, b, idx = _align(df_a, df_b)

    log_a = np.log(a["close"])
    log_b = np.log(b["close"])
    spread = log_a - log_b

    roll_mean = spread.rolling(window, min_periods=window).mean()
    roll_std = spread.rolling(window, min_periods=window).std()
    z = (spread - roll_mean) / roll_std.replace(0.0, np.nan)

    # Rolling (trailing-only) 90th percentile of the spread's own volatility,
    # used to avoid entering during a regime break disguised as dislocation.
    vol_pct90 = roll_std.rolling(500, min_periods=50).quantile(0.9)
    high_vol_flag = roll_std > vol_pct90

    first_bar, last_bar = _session_boundaries(idx)

    out = pd.DataFrame(
        {
            "spread": spread,
            "roll_mean": roll_mean,
            "roll_std": roll_std,
            "z": z,
            "vol_pct90": vol_pct90,
            "high_vol_flag": high_vol_flag,
            "first_bar_of_day": first_bar,
            "last_bar_of_day": last_bar,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, window, z_entry, z_exit, max_hold_bars):
    ind = indicators(df_a, df_b, window, z_entry, z_exit, max_hold_bars)
    idx = ind.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z = ind["z"].values
    high_vol = ind["high_vol_flag"].values
    first_bar = ind["first_bar_of_day"].values
    last_bar = ind["last_bar_of_day"].values

    state = 0  # 0 flat, 1 long spread, -1 short spread
    entry_i = None

    for i in range(n):
        zi = z[i]
        if state == 0:
            if np.isnan(zi) or first_bar[i] or high_vol[i]:
                continue
            if zi < -z_entry:
                entries_long.iloc[i] = True
                state = 1
                entry_i = i
            elif zi > z_entry:
                entries_short.iloc[i] = True
                state = -1
                entry_i = i
        else:
            bars_held = i - entry_i
            force_exit = last_bar[i] or (bars_held >= max_hold_bars)
            mean_revert = (not np.isnan(zi)) and (abs(zi) < z_exit)
            if force_exit or mean_revert:
                if state == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                state = 0
                entry_i = None

    return entries_long, exits_long, entries_short, exits_short