import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_len": (20, 120, "int"),
    "shock_sigma": (1.5, 4.0, "float"),
    "tick_q": (0.70, 0.98, "float"),
    "hold_bars": (4, 48, "int"),
}


def indicators(df_a, df_b, vol_len, shock_sigma, tick_q, hold_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]
    volume_a = df_a["volume"]
    volume_b = df_b["volume"]

    ret_a = close_a.pct_change()
    ret_b = close_b.pct_change()

    std_a = ret_a.rolling(vol_len).std()
    std_b = ret_b.rolling(vol_len).std()

    vol_thresh_a = volume_a.rolling(vol_len).quantile(tick_q)
    vol_thresh_b = volume_b.rolling(vol_len).quantile(tick_q)

    shock_a = (ret_a.abs() >= shock_sigma * std_a) & (volume_a >= vol_thresh_a)
    shock_b = (ret_b.abs() >= shock_sigma * std_b) & (volume_b >= vol_thresh_b)

    ratio = close_a / close_b

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["std_a"] = std_a
    out["std_b"] = std_b
    out["vol_thresh_a"] = vol_thresh_a
    out["vol_thresh_b"] = vol_thresh_b
    out["shock_a"] = shock_a
    out["shock_b"] = shock_b
    out["ratio"] = ratio

    return out


def generate_signals(df_a, df_b, vol_len, shock_sigma, tick_q, hold_bars):
    ind = indicators(df_a, df_b, vol_len, shock_sigma, tick_q, hold_bars)

    shock_a = ind["shock_a"].fillna(False)
    shock_b = ind["shock_b"].fillna(False)
    ret_a = ind["ret_a"]
    ratio = ind["ratio"]

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    # Condicion de entrada base: choque unilateral en la pata A (xbrusd)
    unilateral_shock = shock_a & (~shock_b)
    raw_entry_long = unilateral_shock & (ret_a < 0)   # Brent cae solo -> spread barato -> largo spread
    raw_entry_short = unilateral_shock & (ret_a > 0)  # Brent sube solo -> spread caro -> corto spread

    in_position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0
    ratio_at_entry = np.nan

    ratio_vals = ratio.values
    raw_long_vals = raw_entry_long.values
    raw_short_vals = raw_entry_short.values

    el = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        r = ratio_vals[i]

        if in_position == 1:
            bars_in_pos += 1
            reverted = (not np.isnan(ratio_at_entry)) and (not np.isnan(r)) and (r >= ratio_at_entry)
            timed_out = bars_in_pos >= hold_bars
            if reverted or timed_out:
                xl[i] = True
                in_position = 0
                bars_in_pos = 0
                ratio_at_entry = np.nan
        elif in_position == -1:
            bars_in_pos += 1
            reverted = (not np.isnan(ratio_at_entry)) and (not np.isnan(r)) and (r <= ratio_at_entry)
            timed_out = bars_in_pos >= hold_bars
            if reverted or timed_out:
                xs[i] = True
                in_position = 0
                bars_in_pos = 0
                ratio_at_entry = np.nan

        if in_position == 0:
            if raw_long_vals[i] and not np.isnan(r):
                el[i] = True
                in_position = 1
                bars_in_pos = 0
                ratio_at_entry = r
            elif raw_short_vals[i] and not np.isnan(r):
                es[i] = True
                in_position = -1
                bars_in_pos = 0
                ratio_at_entry = r

    entries_long = pd.Series(el, index=df_a.index)
    entries_short = pd.Series(es, index=df_a.index)
    exits_long = pd.Series(xl, index=df_a.index)
    exits_short = pd.Series(xs, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short