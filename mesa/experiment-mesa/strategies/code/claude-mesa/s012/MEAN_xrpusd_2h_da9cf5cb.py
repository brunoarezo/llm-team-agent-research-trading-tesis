import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_med": (16, 34, "int"),
    "k_in": (2.4, 3.1, "float"),
    "max_hold": (36, 48, "int"),
}


def indicators(df, w_med, k_in, max_hold):
    close = df["close"]

    median = close.rolling(window=w_med, min_periods=w_med).median()
    d = (close - median) / median
    s = d.rolling(window=w_med, min_periods=w_med).std(ddof=0)
    z = d / s
    z = z.where(s > 0)

    out = pd.DataFrame(index=df.index)
    out["median"] = median
    out["d"] = d
    out["s"] = s
    out["z"] = z
    return out


def generate_signals(df, w_med, k_in, max_hold):
    ind = indicators(df, w_med, k_in, max_hold)
    z = ind["z"]

    n = len(df)
    z_vals = z.to_numpy()
    s_vals = ind["s"].to_numpy()

    is_midnight = (df.index.hour == 0) & (df.index.minute == 0)
    midnight_vals = is_midnight.to_numpy() if hasattr(is_midnight, "to_numpy") else np.asarray(is_midnight)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    pending_exit = False

    for t in range(n):
        zt = z_vals[t]
        st = s_vals[t]
        zt_valid = not np.isnan(zt)

        if in_position:
            bars_held += 1
            cross_up = zt_valid and zt >= 0
            hold_expired = bars_held >= max_hold

            if pending_exit:
                if not midnight_vals[t]:
                    exits[t] = True
                    in_position = False
                    pending_exit = False
                    bars_held = 0
                continue

            if cross_up or hold_expired:
                if midnight_vals[t]:
                    pending_exit = True
                else:
                    exits[t] = True
                    in_position = False
                    bars_held = 0
        else:
            if midnight_vals[t]:
                continue
            if not zt_valid or np.isnan(st) or st <= 0:
                continue
            if t == 0:
                continue
            zt_prev = z_vals[t - 1]
            if np.isnan(zt_prev):
                continue
            cross_down = (zt <= -k_in) and (zt_prev > -k_in)
            if cross_down:
                entries[t] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits