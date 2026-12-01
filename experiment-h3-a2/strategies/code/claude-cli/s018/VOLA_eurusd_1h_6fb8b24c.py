import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 40, "int"),
    "n_ref": (50, 300, "int"),
    "q_bajo": (0.05, 0.35, "float"),
    "n_conf": (2, 10, "int"),
}


def indicators(df, n_vol, n_ref, q_bajo, n_conf):
    close = df["close"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))

    rv = log_ret.rolling(window=n_vol, min_periods=n_vol).std()

    rv_q_low = rv.rolling(window=n_ref, min_periods=n_ref).quantile(q_bajo)
    rv_median = rv.rolling(window=n_ref, min_periods=n_ref).median()

    sma_vol = close.rolling(window=n_vol, min_periods=n_vol).mean()

    low_min_prev = low.shift(1).rolling(window=n_conf, min_periods=n_conf).min()

    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "rv": rv,
            "rv_q_low": rv_q_low,
            "rv_median": rv_median,
            "sma_vol": sma_vol,
            "low_min_prev": low_min_prev,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_vol, n_ref, q_bajo, n_conf):
    ind = indicators(df, n_vol, n_ref, q_bajo, n_conf)

    close = df["close"]

    rv_low = ind["rv"] < ind["rv_q_low"]
    rv_low_confirmed = rv_low.rolling(window=n_conf, min_periods=n_conf).sum() >= n_conf
    trend_up = close > ind["sma_vol"]

    entries = (rv_low & rv_low_confirmed & trend_up).fillna(False).astype(bool)

    rv_expanded = ind["rv"] > ind["rv_median"]
    broke_range = close < ind["low_min_prev"]

    exits = (rv_expanded | broke_range).fillna(False).astype(bool)

    return entries, exits