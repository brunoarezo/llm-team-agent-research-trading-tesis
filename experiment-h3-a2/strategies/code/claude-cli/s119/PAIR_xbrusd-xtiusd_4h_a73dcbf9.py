import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (5, 30, "int"),
    "z_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "vol_cap": (1.2, 3.0, "float"),
}


def _atr(df, period=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(period, min_periods=period).mean()
    return atr / close


def indicators(df_a, df_b, lookback, z_n, z_entry, z_exit, vol_cap):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    log_close_a = np.log(a["close"])
    log_close_b = np.log(b["close"])

    ret_cum_a = log_close_a - log_close_a.shift(lookback)
    ret_cum_b = log_close_b - log_close_b.shift(lookback)

    diff = ret_cum_a - ret_cum_b

    mean = diff.rolling(z_n, min_periods=z_n).mean()
    std = diff.rolling(z_n, min_periods=z_n).std(ddof=0)
    zscore = (diff - mean) / std.replace(0, np.nan)

    atr_rel_a = _atr(a, 14)
    atr_rel_b = _atr(b, 14)

    atr_rel_a_med = atr_rel_a.rolling(250, min_periods=250).median()
    atr_rel_b_med = atr_rel_b.rolling(250, min_periods=250).median()

    vol_ok_a = atr_rel_a <= vol_cap * atr_rel_a_med
    vol_ok_b = atr_rel_b <= vol_cap * atr_rel_b_med
    vol_ok = vol_ok_a & vol_ok_b

    out = pd.DataFrame(
        {
            "ret_cum_a": ret_cum_a,
            "ret_cum_b": ret_cum_b,
            "diff": diff,
            "mean": mean,
            "std": std,
            "zscore": zscore,
            "atr_rel_a": atr_rel_a,
            "atr_rel_b": atr_rel_b,
            "atr_rel_a_med": atr_rel_a_med,
            "atr_rel_b_med": atr_rel_b_med,
            "vol_ok": vol_ok,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, lookback, z_n, z_entry, z_exit, vol_cap):
    ind = indicators(df_a, df_b, lookback, z_n, z_entry, z_exit, vol_cap)
    z = ind["zscore"]
    vol_ok = ind["vol_ok"]

    z_stop = z_entry * 2.0
    max_hold = int(z_n)

    valid = z.notna() & vol_ok

    entries_long = valid & (z < -z_entry)
    entries_short = valid & (z > z_entry)

    # Aseguramos exclusividad (no deberían solaparse, pero por seguridad)
    both = entries_long & entries_short
    entries_long = entries_long & ~both
    entries_short = entries_short & ~both

    n = len(z)
    exits_long = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    in_long = False
    in_short = False
    bars_since_entry = 0

    z_vals = z.values
    entries_long_vals = entries_long.values
    entries_short_vals = entries_short.values
    exits_long_vals = np.zeros(n, dtype=bool)
    exits_short_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        zi_valid = not math.isnan(zi) if zi is not None else False
        zi_valid = not pd.isna(zi)

        if in_long:
            bars_since_entry += 1
            should_exit = False
            if zi_valid:
                if abs(zi) < z_exit:
                    should_exit = True
                elif zi < -z_stop:
                    should_exit = True
            if bars_since_entry >= max_hold:
                should_exit = True
            if should_exit:
                exits_long_vals[i] = True
                in_long = False
                bars_since_entry = 0

        elif in_short:
            bars_since_entry += 1
            should_exit = False
            if zi_valid:
                if abs(zi) < z_exit:
                    should_exit = True
                elif zi > z_stop:
                    should_exit = True
            if bars_since_entry >= max_hold:
                should_exit = True
            if should_exit:
                exits_short_vals[i] = True
                in_short = False
                bars_since_entry = 0

        if not in_long and not in_short:
            if entries_long_vals[i]:
                in_long = True
                bars_since_entry = 0
            elif entries_short_vals[i]:
                in_short = True
                bars_since_entry = 0

    exits_long = pd.Series(exits_long_vals, index=z.index)
    exits_short = pd.Series(exits_short_vals, index=z.index)

    return entries_long, exits_long, entries_short, exits_short