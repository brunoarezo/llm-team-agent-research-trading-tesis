import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_len": (2, 15, "int"),
    "slow_len": (60, 300, "int"),
    "z_len": (10, 80, "int"),
    "z_in": (1.5, 4.0, "float"),
    "z_out": (0.1, 1.2, "float"),
}


def indicators(df_a, df_b, fast_len, slow_len, z_len, z_in, z_out):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)

    sma_fast = r.rolling(window=fast_len, min_periods=fast_len).mean()
    sma_slow = r.rolling(window=slow_len, min_periods=slow_len).mean()

    d = sma_fast - sma_slow

    mean_d = d.rolling(window=z_len, min_periods=z_len).mean()
    std_d = d.rolling(window=z_len, min_periods=z_len).std()

    z = (d - mean_d) / std_d.replace(0, np.nan)

    out = pd.DataFrame(index=r.index)
    out["r"] = r
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["d"] = d
    out["mean_d"] = mean_d
    out["std_d"] = std_d
    out["z"] = z
    return out


def generate_signals(df_a, df_b, fast_len, slow_len, z_len, z_in, z_out):
    ind = indicators(df_a, df_b, fast_len, slow_len, z_len, z_in, z_out)
    z = ind["z"]

    valid = z.notna()

    long_entries = valid & (z < -z_in)
    short_entries = valid & (z > z_in)

    exit_cond = valid & (z.abs() < z_out)

    n = len(z)
    long_exits = pd.Series(False, index=z.index)
    short_exits = pd.Series(False, index=z.index)

    in_long = False
    in_short = False

    for i in range(n):
        le = bool(long_entries.iloc[i])
        se = bool(short_entries.iloc[i])
        xc = bool(exit_cond.iloc[i])

        if in_long:
            if xc:
                long_exits.iloc[i] = True
                in_long = False
        if in_short:
            if xc:
                short_exits.iloc[i] = True
                in_short = False

        if not in_long and not in_short:
            if le:
                in_long = True
            elif se:
                in_short = True
        else:
            long_entries.iloc[i] = False
            short_entries.iloc[i] = False

    return long_entries, long_exits, short_entries, short_exits