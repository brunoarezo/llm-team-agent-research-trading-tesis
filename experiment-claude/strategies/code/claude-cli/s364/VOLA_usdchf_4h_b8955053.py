import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "rank_n": (50, 250, "float"),
    "compress_pct": (5.0, 35.0, "float"),
    "break_n": (10, 60, "int"),
    "hold_max": (5, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df, atr_n, rank_n, compress_pct, break_n, hold_max):
    rank_n_i = int(round(rank_n))

    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Percentil rank del ATR actual dentro de su propia distribución histórica
    # (solo usando datos hasta la barra actual, ventana rank_n_i).
    def pct_rank(x):
        if np.isnan(x[-1]):
            return np.nan
        last = x[-1]
        valid = x[~np.isnan(x)]
        if len(valid) == 0:
            return np.nan
        return (valid <= last).sum() / len(valid) * 100.0

    atr_pctrank = atr.rolling(rank_n_i, min_periods=max(atr_n, 10)).apply(pct_rank, raw=True)

    prior_high = df["high"].shift(1).rolling(break_n, min_periods=break_n).max()
    prior_low = df["low"].shift(1).rolling(break_n, min_periods=break_n).min()
    range_mid = (prior_high + prior_low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pctrank"] = atr_pctrank
    out["prior_high"] = prior_high
    out["prior_low"] = prior_low
    out["range_mid"] = range_mid
    out["compress_pct"] = compress_pct
    out["hold_max"] = hold_max
    return out


def generate_signals(df, atr_n, rank_n, compress_pct, break_n, hold_max):
    ind = indicators(df, atr_n, rank_n, compress_pct, break_n, hold_max)

    compression = ind["atr_pctrank"] <= compress_pct
    breakout = df["close"] > ind["prior_high"]

    entries = (compression & breakout).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    range_mid = ind["range_mid"].values
    atr_vals = ind["atr"].values
    entries_arr = entries.values
    hold_max_i = int(round(hold_max))

    in_pos = False
    bars_in_pos = 0
    max_close_since_entry = -np.inf
    entry_range_mid = np.nan

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            if close[i] > max_close_since_entry:
                max_close_since_entry = close[i]

            failed_breakout = (not np.isnan(entry_range_mid)) and (close[i] < entry_range_mid)
            held_too_long = bars_in_pos >= hold_max_i
            atr_i = atr_vals[i]
            trailing_stop_hit = (not np.isnan(atr_i)) and (close[i] < max_close_since_entry - 1.5 * atr_i)

            if failed_breakout or held_too_long or trailing_stop_hit:
                exits.iloc[i] = True
                in_pos = False
                bars_in_pos = 0
                max_close_since_entry = -np.inf
                entry_range_mid = np.nan
                continue

        if (not in_pos) and entries_arr[i]:
            in_pos = True
            bars_in_pos = 0
            max_close_since_entry = close[i]
            entry_range_mid = range_mid[i]

    return entries, exits