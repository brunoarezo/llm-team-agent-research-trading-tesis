import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "exit_hour": (0, 23, "int"),
    "vol_cap": (60.0, 100.0, "float"),
    "max_hold": (6, 30, "int"),
}


def indicators(df, entry_hour, exit_hour, vol_cap, max_hold):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    realized_vol = log_ret.rolling(30, min_periods=30).std()

    vol_pct = realized_vol.rolling(250, min_periods=50).apply(
        lambda x: (x.rank(pct=True).iloc[-1]) * 100.0, raw=False
    )

    hour = df.index.hour
    dow = df.index.dayofweek  # Monday=0 ... Sunday=6, Friday=4

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_percentile"] = vol_pct
    out["hour"] = hour
    out["dow"] = dow
    return out


def generate_signals(df, entry_hour, exit_hour, vol_cap, max_hold):
    ind = indicators(df, entry_hour, exit_hour, vol_cap, max_hold)

    hour = ind["hour"]
    dow = ind["dow"]
    vol_percentile = ind["vol_percentile"]

    is_friday = (dow == 4)
    is_monday = (dow == 0)

    entry_mask = is_friday & (hour == entry_hour)
    vol_ok = vol_percentile <= vol_cap
    # Si aun no hay suficiente historia para el percentil, se permite la entrada
    # (no se penaliza por falta de datos, no es informacion futura).
    vol_ok = vol_ok | vol_percentile.isna()

    entries = (entry_mask & vol_ok).fillna(False)

    exit_candidate = (is_monday & (hour >= exit_hour)).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_candidate_arr = exit_candidate.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_candidate_arr[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)
    entries = pd.Series(entries_arr, index=df.index)

    return entries, exits