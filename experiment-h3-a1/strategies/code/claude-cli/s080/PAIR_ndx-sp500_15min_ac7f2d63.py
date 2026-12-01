import pandas as pd
import numpy as np

PARAM_SPACE = {
    "zwin": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.2, 1.5, "float"),
    "disloc_k": (1.0, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, zwin, z_in, z_out, disloc_k, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    mean = spread.rolling(zwin).mean()
    std = spread.rolling(zwin).std()
    zscore = (spread - mean) / std.replace(0, np.nan)

    ret_a = close_a.pct_change()
    ret_b = close_b.pct_change()

    atr_a = (df_a["high"] - df_a["low"]).rolling(zwin).mean()
    atr_b = (df_b["high"] - df_b["low"]).rolling(zwin).mean()

    ref_price_a = close_a.shift(1)
    ref_price_b = close_b.shift(1)
    atr_pct_a = (atr_a / ref_price_a).replace(0, np.nan)
    atr_pct_b = (atr_b / ref_price_b).replace(0, np.nan)

    shock_a = ret_a.shift(1) / atr_pct_a.shift(1)
    shock_b = ret_b.shift(1) / atr_pct_b.shift(1)

    disloc_a_only = (shock_a.abs() > disloc_k) & (shock_b.abs() <= disloc_k)
    disloc_b_only = (shock_b.abs() > disloc_k) & (shock_a.abs() <= disloc_k)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["shock_a"] = shock_a
    out["shock_b"] = shock_b
    out["disloc_a_only"] = disloc_a_only
    out["disloc_b_only"] = disloc_b_only

    return out


def generate_signals(df_a, df_b, zwin, z_in, z_out, disloc_k, hold_max):
    ind = indicators(df_a, df_b, zwin, z_in, z_out, disloc_k, hold_max)

    zscore = ind["zscore"]
    disloc_a_only = ind["disloc_a_only"]
    disloc_b_only = ind["disloc_b_only"]

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    valid = zscore.notna()

    # Spread barato: z < -z_in, causado por movimiento anómalo de A (ndx)
    raw_long_entry = valid & (zscore < -z_in) & disloc_a_only
    # Spread caro: z > +z_in, causado por movimiento anómalo de A (ndx)
    raw_short_entry = valid & (zscore > z_in) & disloc_a_only

    exit_signal = valid & (zscore.abs() < z_out)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    zvals = zscore.values
    long_entry_vals = raw_long_entry.values
    short_entry_vals = raw_short_entry.values
    exit_vals = exit_signal.values

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if not np.isfinite(zvals[i]) if False else False:
            pass

        if position == 0:
            if long_entry_vals[i] and not short_entry_vals[i]:
                position = 1
                bars_in_pos = 0
                el[i] = True
            elif short_entry_vals[i] and not long_entry_vals[i]:
                position = -1
                bars_in_pos = 0
                es[i] = True
        elif position == 1:
            bars_in_pos += 1
            if exit_vals[i] or bars_in_pos >= hold_max:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exit_vals[i] or bars_in_pos >= hold_max:
                xs[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(el, index=df_a.index)
    exits_long = pd.Series(xl, index=df_a.index)
    entries_short = pd.Series(es, index=df_a.index)
    exits_short = pd.Series(xs, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short