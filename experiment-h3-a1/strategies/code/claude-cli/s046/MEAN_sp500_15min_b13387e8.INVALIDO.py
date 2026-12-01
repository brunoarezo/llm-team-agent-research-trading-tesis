import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "z_in": (1.0, 3.5, "float"),
    "act_min": (1.0, 3.0, "float"),
    "rec_min": (0.3, 0.9, "float"),
    "hold_max": (2, 16, "int"),
}


def _session_mask(df, sess_start=14.5, sess_end=20.75):
    hour = df.index.hour + df.index.minute / 60.0
    return (hour >= sess_start) & (hour <= sess_end)


def indicators(df, vol_n, z_in, act_min, rec_min, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    close_prev = close.shift(1)
    ret = np.log(close / close_prev)

    sigma = ret.shift(1).rolling(vol_n, min_periods=vol_n).std()
    z = ret / sigma

    vol_mean = volume.shift(1).rolling(vol_n, min_periods=vol_n).mean()
    act = volume / vol_mean

    rng = (high - low).replace(0.0, np.nan)
    rec = (close - low) / rng

    in_session = _session_mask(df)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sigma"] = sigma
    out["z"] = z
    out["act"] = act
    out["rec"] = rec
    out["in_session"] = in_session
    return out


def generate_signals(df, vol_n, z_in, act_min, rec_min, hold_max):
    ind = indicators(df, vol_n, z_in, act_min, rec_min, hold_max)

    z = ind["z"]
    act = ind["act"]
    rec = ind["rec"]
    in_session = ind["in_session"]

    close = df["close"]
    high = df["high"]
    low = df["low"]

    valid = z.notna() & act.notna() & rec.notna()

    entry_cond = (
        valid
        & in_session
        & (z < -z_in)
        & (act > act_min)
        & (rec > rec_min)
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_cond_np = entry_cond.to_numpy()
    in_session_np = in_session.to_numpy()
    close_np = close.to_numpy()
    high_np = high.to_numpy()
    low_np = low.to_numpy()

    in_position = False
    bars_held = 0
    entry_high = np.nan
    entry_low = np.nan
    i = 0
    while i < n:
        if not in_position:
            if entry_cond_np[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
                entry_high = high_np[i]
                entry_low = low_np[i]
        else:
            bars_held += 1
            reached_target = close_np[i] > entry_high
            invalidated = close_np[i] < entry_low
            timed_out = bars_held >= hold_max
            session_end = not in_session_np[i]

            if reached_target or invalidated or timed_out or session_end:
                exits[i] = True
                in_position = False
                bars_held = 0
                entry_high = np.nan
                entry_low = np.nan
        i += 1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits