import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (10, 80, "int"),
    "z_in": (1.0, 3.5, "float"),
    "z_out": (0.1, 1.5, "float"),
    "exp_mult": (1.2, 3.5, "float"),
    "hold_max": (3, 30, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df_a, df_b, z_n, z_in, z_out, exp_mult, hold_max):
    df_a = df_a.reindex(df_a.index.union(df_b.index)).sort_index()
    df_b = df_b.reindex(df_a.index).sort_index()
    common_idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[common_idx]
    df_b = df_b.loc[common_idx]

    s = np.log(df_a["close"]) - np.log(df_b["close"])
    sma = s.rolling(z_n, min_periods=z_n).mean()
    std = s.rolling(z_n, min_periods=z_n).std()
    z = (s - sma) / std

    tr_a = _true_range(df_a)
    tr_b = _true_range(df_b)
    atr_a = tr_a.rolling(z_n, min_periods=z_n).mean()
    atr_b = tr_b.rolling(z_n, min_periods=z_n).mean()

    expansion_a = tr_a > (exp_mult * atr_a)
    expansion_b = tr_b > (exp_mult * atr_b)
    expansion = expansion_a | expansion_b

    out = pd.DataFrame(index=common_idx)
    out["spread"] = s
    out["sma"] = sma
    out["std"] = std
    out["zscore"] = z
    out["tr_a"] = tr_a
    out["tr_b"] = tr_b
    out["atr_a"] = atr_a
    out["atr_b"] = atr_b
    out["expansion"] = expansion
    return out


def generate_signals(df_a, df_b, z_n, z_in, z_out, exp_mult, hold_max):
    ind = indicators(df_a, df_b, z_n, z_in, z_out, exp_mult, hold_max)
    idx = ind.index

    z = ind["zscore"]
    expansion = ind["expansion"]

    cheap = (z < -z_in) & expansion
    expensive = (z > z_out) & expansion

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    in_long = False
    in_short = False
    bars_in_pos = 0

    z_vals = z.values
    cheap_vals = cheap.values
    expensive_vals = expensive.values
    valid_vals = z.notna().values

    for i in range(len(idx)):
        if not valid_vals[i]:
            continue

        if in_long:
            bars_in_pos += 1
            if z_vals[i] > -z_out or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                in_long = False
                bars_in_pos = 0
            continue

        if in_short:
            bars_in_pos += 1
            if z_vals[i] < z_out or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                in_short = False
                bars_in_pos = 0
            continue

        if cheap_vals[i]:
            entries_long.iloc[i] = True
            in_long = True
            bars_in_pos = 0
        elif expensive_vals[i]:
            entries_short.iloc[i] = True
            in_short = True
            bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short