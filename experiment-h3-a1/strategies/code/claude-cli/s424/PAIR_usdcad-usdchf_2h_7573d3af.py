import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_window": (20, 150, "int"),
    "entry_z": (0.5, 4.0, "float"),
    "exit_z": (0.0, 1.5, "float"),
    "max_hold": (5, 60, "int"),
}


def indicators(df_a, df_b, vol_window, entry_z, exit_z, max_hold):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    spread = np.log(close_a) - np.log(close_b)
    spread_mean = spread.rolling(vol_window, min_periods=vol_window).mean()

    true_range = spread.diff().abs()
    atr = true_range.rolling(vol_window, min_periods=vol_window).mean()
    atr_safe = atr.replace(0.0, np.nan)

    norm_dev = (spread - spread_mean) / atr_safe

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "atr": atr,
            "norm_dev": norm_dev,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, vol_window, entry_z, exit_z, max_hold):
    ind = indicators(df_a, df_b, vol_window, entry_z, exit_z, max_hold)
    norm_dev = ind["norm_dev"]
    prev = norm_dev.shift(1)

    idx = norm_dev.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    nd = norm_dev.to_numpy()
    pv = prev.to_numpy()

    state = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        cur = nd[i]
        pr = pv[i]
        if np.isnan(cur) or np.isnan(pr):
            continue

        if state == 0:
            if pr >= -entry_z and cur < -entry_z:
                entries_long.iat[i] = True
                state = 1
                bars_held = 0
            elif pr <= entry_z and cur > entry_z:
                entries_short.iat[i] = True
                state = -1
                bars_held = 0

        elif state == 1:
            bars_held += 1
            crossed_back = (pr <= -exit_z) and (cur > -exit_z)
            if crossed_back or bars_held >= max_hold:
                exits_long.iat[i] = True
                state = 0
                bars_held = 0

        elif state == -1:
            bars_held += 1
            crossed_back = (pr >= exit_z) and (cur < exit_z)
            if crossed_back or bars_held >= max_hold:
                exits_short.iat[i] = True
                state = 0
                bars_held = 0

    return entries_long, exits_long, entries_short, exits_short