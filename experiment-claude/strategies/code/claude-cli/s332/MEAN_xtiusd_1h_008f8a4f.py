import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (200, 800, "int"),
    "exp_pctl": (0.55, 0.90, "float"),
    "close_pctl": (0.10, 0.45, "float"),
    "confirm_bars": (2, 12, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, lookback, exp_pctl, close_pctl, confirm_bars, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low
    rng_safe = rng.replace(0.0, np.nan)

    lb = max(int(lookback), 2)
    min_p = max(int(lb * 0.5), 10)

    rango_pct = rng.rolling(lb, min_periods=min_p).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )

    cierre_rel = (close - low) / rng_safe
    cierre_rel = cierre_rel.clip(lower=0.0, upper=1.0)

    cb = max(int(confirm_bars), 1)
    close_shifted = close.shift(cb)
    bajista = close < close_shifted

    out = pd.DataFrame(index=df.index)
    out["rango"] = rng
    out["rango_pct"] = rango_pct
    out["cierre_rel"] = cierre_rel
    out["close_shifted"] = close_shifted
    out["bajista"] = bajista.astype(float)

    return out


def generate_signals(df, lookback, exp_pctl, close_pctl, confirm_bars, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, lookback, exp_pctl, close_pctl, confirm_bars, hold_max)

    rango_pct = ind["rango_pct"]
    cierre_rel = ind["cierre_rel"]
    bajista = ind["bajista"].astype(bool)

    setup = (
        (rango_pct >= exp_pctl)
        & (cierre_rel <= close_pctl)
        & bajista
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()
    setup_arr = setup.to_numpy()

    hm = max(int(hold_max), 1)

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    entry_low = np.nan
    entry_range = np.nan

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            stop_level = entry_low - 0.5 * entry_range

            hit_target = close_arr[i] >= entry_high
            hit_stop = close_arr[i] <= stop_level
            hit_time = bars_held >= hm

            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
                entry_low = np.nan
                entry_range = np.nan
                continue

        if (not in_position) and setup_arr[i]:
            entries_arr[i] = True
            in_position = True
            entry_idx = i
            entry_high = high_arr[i]
            entry_low = low_arr[i]
            entry_range = high_arr[i] - low_arr[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits