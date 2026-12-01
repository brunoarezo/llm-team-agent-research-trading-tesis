import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_anchor": (30, 150, "int"),
    "n_form": (4, 24, "int"),
    "entry_z": (1.2, 3.0, "float"),
    "exit_z": (0.2, 1.2, "float"),
    "max_hold": (6, 48, "int"),
}


def _core(df_a, df_b, n_anchor, n_form, entry_z, exit_z, max_hold):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    u = log_a - log_b
    a = u.rolling(n_anchor, min_periods=n_anchor).median()

    dev = u - a
    abs_dev = dev.abs()
    mad = abs_dev.rolling(n_anchor, min_periods=n_anchor).median()
    s = 1.4826 * mad

    de = log_a - log_a.shift(n_form)
    dg = log_b - log_b.shift(n_form)
    opposite = (de * dg) < 0

    hour = pd.Series(idx.hour, index=idx)
    session_ok = (hour >= 7) & (hour < 20)

    z = pd.Series(np.nan, index=idx)
    valid = s > 0
    z.loc[valid] = dev.loc[valid] / s.loc[valid]

    return {
        "u": u,
        "anchor": a,
        "dev": dev,
        "s": s,
        "z": z,
        "de": de,
        "dg": dg,
        "opposite": opposite,
        "session_ok": session_ok,
        "close_a": close_a,
        "close_b": close_b,
    }


def indicators(df_a, df_b, n_anchor, n_form, entry_z, exit_z, max_hold):
    c = _core(df_a, df_b, n_anchor, n_form, entry_z, exit_z, max_hold)
    out = pd.DataFrame(
        {
            "u": c["u"],
            "anchor": c["anchor"],
            "dev": c["dev"],
            "s": c["s"],
            "z": c["z"],
            "de": c["de"],
            "dg": c["dg"],
            "opposite": c["opposite"],
            "session_ok": c["session_ok"],
        },
        index=c["u"].index,
    )
    return out


def generate_signals(df_a, df_b, n_anchor, n_form, entry_z, exit_z, max_hold):
    c = _core(df_a, df_b, n_anchor, n_form, entry_z, exit_z, max_hold)
    idx = c["u"].index

    dev = c["dev"]
    s = c["s"]
    z = c["z"]
    opposite = c["opposite"].fillna(False)
    session_ok = c["session_ok"]

    valid = s.notna() & (s > 0) & z.notna()

    cheap = valid & (dev < -entry_z * s) & opposite & session_ok
    expensive = valid & (dev > entry_z * s) & opposite & session_ok

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    abs_dev = dev.abs()
    exit_condition = valid & (abs_dev < exit_z * s)

    position = 0
    bars_in_pos = 0

    cheap_arr = cheap.to_numpy()
    expensive_arr = expensive.to_numpy()
    exit_arr = exit_condition.to_numpy()
    valid_arr = valid.to_numpy()

    el = np.zeros(len(idx), dtype=bool)
    xl = np.zeros(len(idx), dtype=bool)
    es = np.zeros(len(idx), dtype=bool)
    xs = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        if position == 0:
            if cheap_arr[i]:
                position = 1
                bars_in_pos = 0
                el[i] = True
            elif expensive_arr[i]:
                position = -1
                bars_in_pos = 0
                es[i] = True
        else:
            bars_in_pos += 1
            do_exit = False
            if valid_arr[i] and exit_arr[i]:
                do_exit = True
            elif bars_in_pos >= max_hold:
                do_exit = True

            if do_exit:
                if position == 1:
                    xl[i] = True
                else:
                    xs[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(el, index=idx)
    exits_long = pd.Series(xl, index=idx)
    entries_short = pd.Series(es, index=idx)
    exits_short = pd.Series(xs, index=idx)

    return entries_long, exits_long, entries_short, exits_short