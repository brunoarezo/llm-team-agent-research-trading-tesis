import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "anchor_n": (40, 250, "int"),
    "z_in": (1.2, 3.2, "float"),
    "z_out": (0.1, 1.2, "float"),
    "hold_max": (5, 80, "int"),
}


def _zscore(df_a, df_b, anchor_n):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = (log_a - log_b).reindex(df_a.index.union(df_b.index)).sort_index()
    r = r.loc[df_a.index]

    median = r.rolling(window=anchor_n, min_periods=anchor_n).median()
    abs_dev = (r - median).abs()
    mad = abs_dev.rolling(window=anchor_n, min_periods=anchor_n).median()

    denom = 1.4826 * mad
    denom_safe = denom.replace(0.0, np.nan)
    z = (r - median) / denom_safe

    return r, median, mad, z


def indicators(df_a, df_b, anchor_n, z_in, z_out, hold_max):
    r, median, mad, z = _zscore(df_a, df_b, anchor_n)
    abs_z = z.abs()
    abs_z_prev = abs_z.shift(1)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = r
    out["median"] = median
    out["mad"] = mad
    out["zscore"] = z
    out["abs_zscore"] = abs_z
    out["abs_zscore_prev"] = abs_z_prev
    return out


def generate_signals(df_a, df_b, anchor_n, z_in, z_out, hold_max):
    r, median, mad, z = _zscore(df_a, df_b, anchor_n)

    valid = z.notna()
    abs_z = z.abs()
    abs_z_prev = abs_z.shift(1)
    # dislocación en curso: la desviación previa era menor que la actual
    widening = valid & abs_z_prev.notna() & (abs_z_prev < abs_z)

    raw_long_entry = valid & widening & (z < -z_in)
    raw_short_entry = valid & widening & (z > z_in)

    exit_signal = valid & (abs_z < z_out)

    n = len(df_a.index)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    raw_long_arr = raw_long_entry.to_numpy()
    raw_short_arr = raw_short_entry.to_numpy()
    exit_arr = exit_signal.to_numpy()
    valid_arr = valid.to_numpy()

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_arr[i]:
            continue

        if position == 1:
            bars_in_trade += 1
            if exit_arr[i] or bars_in_trade >= hold_max:
                xl[i] = True
                position = 0
                bars_in_trade = 0
        elif position == -1:
            bars_in_trade += 1
            if exit_arr[i] or bars_in_trade >= hold_max:
                xs[i] = True
                position = 0
                bars_in_trade = 0

        if position == 0:
            if raw_long_arr[i] and not raw_short_arr[i]:
                el[i] = True
                position = 1
                bars_in_trade = 0
            elif raw_short_arr[i] and not raw_long_arr[i]:
                es[i] = True
                position = -1
                bars_in_trade = 0

    entries_long = pd.Series(el, index=df_a.index)
    exits_long = pd.Series(xl, index=df_a.index)
    entries_short = pd.Series(es, index=df_a.index)
    exits_short = pd.Series(xs, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short