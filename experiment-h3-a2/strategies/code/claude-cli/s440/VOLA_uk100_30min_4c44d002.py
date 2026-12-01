import pandas as pd
import numpy as np

PARAM_SPACE = {
    "short_len": (8, 24, "int"),
    "long_len": (100, 400, "int"),
    "enter_ratio": (0.5, 0.8, "float"),
    "exit_ratio": (1.0, 1.4, "float"),
}


def indicators(df, short_len, long_len, enter_ratio, exit_ratio):
    log_ret = np.log(df["close"] / df["close"].shift(1))

    rv_short = log_ret.rolling(short_len).std()
    rv_long = log_ret.rolling(long_len).std()

    ratio = rv_short / rv_long
    rv_long_median = rv_long.rolling(500, min_periods=500).median()

    close_shift = df["close"].shift(short_len)
    recovering = df["close"] > close_shift

    out = pd.DataFrame(index=df.index)
    out["rv_short"] = rv_short
    out["rv_long"] = rv_long
    out["ratio"] = ratio
    out["rv_long_median"] = rv_long_median
    out["recovering"] = recovering.astype(float)
    return out


def generate_signals(df, short_len, long_len, enter_ratio, exit_ratio):
    ind = indicators(df, short_len, long_len, enter_ratio, exit_ratio)

    ratio = ind["ratio"]
    rv_long = ind["rv_long"]
    rv_long_median = ind["rv_long_median"]
    recovering = ind["recovering"] > 0.5

    valid = ratio.notna() & rv_long.notna() & rv_long_median.notna()

    enter_cond = (ratio <= enter_ratio) & (rv_long > rv_long_median) & recovering & valid
    exit_cond = (ratio >= exit_ratio) & valid

    entries = enter_cond.fillna(False)
    exits = exit_cond.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits