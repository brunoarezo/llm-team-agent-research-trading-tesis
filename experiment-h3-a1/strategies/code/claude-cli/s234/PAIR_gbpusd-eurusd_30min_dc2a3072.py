import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
    "atr_win": (10, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df_a, df_b, z_win, z_in, z_out, hold_max, atr_win):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    log_a = np.log(a["close"])
    log_b = np.log(b["close"])
    spread = log_a - log_b

    mean = spread.rolling(z_win, min_periods=z_win).mean()
    std = spread.rolling(z_win, min_periods=z_win).std(ddof=0)
    zscore = (spread - mean) / std.replace(0.0, np.nan)

    tr_a = _true_range(a)
    tr_b = _true_range(b)
    atr_joint = (tr_a + tr_b).rolling(atr_win, min_periods=atr_win).mean()
    atr_median_ref = atr_joint.rolling(10 * atr_win, min_periods=10 * atr_win).median()

    out = pd.DataFrame(
        {
            "spread": spread,
            "mean": mean,
            "std": std,
            "zscore": zscore,
            "atr_joint": atr_joint,
            "atr_median_ref": atr_median_ref,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, z_win, z_in, z_out, hold_max, atr_win):
    ind = indicators(df_a, df_b, z_win, z_in, z_out, hold_max, atr_win)
    idx = ind.index

    z = ind["zscore"]
    vol_ok = ind["atr_joint"] > ind["atr_median_ref"]
    valid = z.notna() & vol_ok

    cheap = valid & (z <= -z_in)   # largo del spread: A barato frente a B
    expensive = valid & (z >= z_in)  # corto del spread: A caro frente a B
    exit_zone = z.abs() <= z_out

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 flat, 1 largo spread, -1 corto spread
    bars_in_pos = 0

    z_vals = z.values
    cheap_vals = cheap.values
    expensive_vals = expensive.values
    exit_vals = exit_zone.values
    valid_vals = valid.values

    for i in range(len(idx)):
        if position == 0:
            if cheap_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif expensive_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            do_exit = False
            if valid_vals[i] and exit_vals[i]:
                do_exit = True
            elif not valid_vals[i]:
                do_exit = False
            if bars_in_pos >= hold_max:
                do_exit = True

            if do_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short