import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (60, 400, "int"),
    "entry_z": (1.2, 3.5, "float"),
    "exit_z": (0.1, 1.2, "float"),
    "atr_period": (5, 30, "int"),
    "hold_max": (12, 84, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, atr_period, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    mean_s = spread.rolling(lookback, min_periods=lookback).mean()
    std_s = spread.rolling(lookback, min_periods=lookback).std(ddof=0)
    z = (spread - mean_s) / std_s.replace(0.0, np.nan)

    prev_close_a = close_a.shift(1)
    tr_a = pd.concat(
        [
            df_a["high"] - df_a["low"],
            (df_a["high"] - prev_close_a).abs(),
            (df_a["low"] - prev_close_a).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_a = tr_a.rolling(atr_period, min_periods=atr_period).mean()
    atr_rel_a = atr_a / close_a

    prev_close_b = close_b.shift(1)
    tr_b = pd.concat(
        [
            df_b["high"] - df_b["low"],
            (df_b["high"] - prev_close_b).abs(),
            (df_b["low"] - prev_close_b).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_b = tr_b.rolling(atr_period, min_periods=atr_period).mean()
    atr_rel_b = atr_b / close_b

    dispersion = (atr_rel_a + atr_rel_b) / 2.0
    dispersion_median = dispersion.rolling(lookback, min_periods=lookback).median()
    wide_enough = dispersion > dispersion_median

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean_spread"] = mean_s
    out["std_spread"] = std_s
    out["z"] = z
    out["dispersion"] = dispersion
    out["dispersion_median"] = dispersion_median
    out["wide_enough"] = wide_enough
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, atr_period, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, atr_period, hold_max)
    z = ind["z"]
    wide_enough = ind["wide_enough"].fillna(False)

    valid = z.notna()

    raw_long_entry = valid & wide_enough & (z <= -entry_z)
    raw_short_entry = valid & wide_enough & (z >= entry_z)
    raw_exit_signal = valid & (z.abs() <= exit_z)

    n = len(z)
    idx = z.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    rl = raw_long_entry.to_numpy()
    rs = raw_short_entry.to_numpy()
    rx = raw_exit_signal.to_numpy()

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        if position == 0:
            if rl[i]:
                position = 1
                bars_in_pos = 0
                el[i] = True
            elif rs[i]:
                position = -1
                bars_in_pos = 0
                es[i] = True
        else:
            bars_in_pos += 1
            time_out = bars_in_pos >= hold_max
            if position == 1:
                if rx[i] or time_out:
                    xl[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if rx[i] or time_out:
                    xs[i] = True
                    position = 0
                    bars_in_pos = 0

    entries_long = pd.Series(el, index=idx)
    exits_long = pd.Series(xl, index=idx)
    entries_short = pd.Series(es, index=idx)
    exits_short = pd.Series(xs, index=idx)

    return entries_long, exits_long, entries_short, exits_short