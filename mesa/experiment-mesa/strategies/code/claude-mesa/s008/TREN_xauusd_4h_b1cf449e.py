import numpy as np
import pandas as pd

PARAM_SPACE = {
    "w": (10, 60, "int"),
    "retr_max": (0.25, 0.75, "float"),
    "vel_ratio_max": (0.30, 0.90, "float"),
    "hold_max": (4, 20, "int"),
}


def indicators(df, w, retr_max, vel_ratio_max, hold_max):
    n = len(df)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)

    i_lo_abs = np.full(n, np.nan)
    i_hi_abs = np.full(n, np.nan)
    leg = np.full(n, np.nan)
    retr = np.full(n, np.nan)
    v_up = np.full(n, np.nan)
    v_dn = np.full(n, np.nan)
    vel_ratio = np.full(n, np.nan)

    for i in range(n):
        if i < w - 1:
            continue
        start = i - w + 1
        low_win = low[start:i + 1]
        high_win = high[start:i + 1]

        lo_rel = int(np.argmin(low_win))
        hi_rel = int(np.argmax(high_win))
        lo_abs = start + lo_rel
        hi_abs = start + hi_rel

        leg_val = high[hi_abs] - low[lo_abs]

        i_lo_abs[i] = lo_abs
        i_hi_abs[i] = hi_abs
        leg[i] = leg_val

        if leg_val > 0:
            retr_val = (high[hi_abs] - close[i]) / leg_val
            retr[i] = retr_val

            up_den = max(1, hi_abs - lo_abs)
            dn_den = max(1, i - hi_abs)

            v_up_val = leg_val / up_den
            v_dn_val = (high[hi_abs] - close[i]) / dn_den

            v_up[i] = v_up_val
            v_dn[i] = v_dn_val

            if v_up_val > 0:
                vel_ratio[i] = v_dn_val / v_up_val

    out = pd.DataFrame(
        {
            "i_lo_abs": i_lo_abs,
            "i_hi_abs": i_hi_abs,
            "leg": leg,
            "retr": retr,
            "v_up": v_up,
            "v_dn": v_dn,
            "vel_ratio": vel_ratio,
            "high_at_hi": np.where(
                np.isnan(i_hi_abs), np.nan, high[np.nan_to_num(i_hi_abs, nan=0).astype(int)]
            ),
        },
        index=df.index,
    )
    return out


def generate_signals(df, w, retr_max, vel_ratio_max, hold_max):
    n = len(df)
    ind = indicators(df, w, retr_max, vel_ratio_max, hold_max)

    i_lo_abs = ind["i_lo_abs"].to_numpy()
    i_hi_abs = ind["i_hi_abs"].to_numpy()
    leg = ind["leg"].to_numpy()
    retr = ind["retr"].to_numpy()
    vel_ratio = ind["vel_ratio"].to_numpy()
    high_at_hi = ind["high_at_hi"].to_numpy()

    close = df["close"].to_numpy(dtype=float)
    hours = df.index.hour

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_bar = -1
    target_level = None
    stop_level = None

    for i in range(n):
        hour_ok = hours[i] != 0

        if not in_position:
            if (
                hour_ok
                and not np.isnan(leg[i])
                and leg[i] > 0
                and i_hi_abs[i] > i_lo_abs[i]
                and not np.isnan(retr[i])
                and 0.20 <= retr[i] <= retr_max
                and not np.isnan(vel_ratio[i])
                and vel_ratio[i] <= vel_ratio_max
            ):
                entries.iloc[i] = True
                in_position = True
                entry_bar = i
                target_level = high_at_hi[i]
                stop_level = high_at_hi[i] - 0.80 * leg[i]
        else:
            if hour_ok:
                c = close[i]
                cond_target = c >= target_level
                cond_stop = c <= stop_level
                cond_time = (i - entry_bar) >= hold_max
                if cond_target or cond_stop or cond_time:
                    exits.iloc[i] = True
                    in_position = False
                    entry_bar = -1
                    target_level = None
                    stop_level = None

    return entries, exits