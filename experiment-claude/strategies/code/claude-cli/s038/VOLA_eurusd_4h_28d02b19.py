import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 40, "int"),
    "p_vol": (10.0, 40.0, "float"),
    "n_ma": (10, 60, "int"),
    "p_exit": (60.0, 90.0, "float"),
}


def indicators(df, n_vol, p_vol, n_ma, p_exit):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    realized_vol = log_ret.rolling(n_vol).std()

    vol_pct_rank = realized_vol.rolling(250).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    ma = close.rolling(n_ma).mean()

    min_prev = close.shift(1).rolling(n_vol).min()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_vol"] = realized_vol
    out["vol_pct_rank"] = vol_pct_rank
    out["ma"] = ma
    out["min_prev_n_vol"] = min_prev
    out["p_vol_threshold"] = p_vol
    out["p_exit_threshold"] = p_exit
    return out


def generate_signals(df, n_vol, p_vol, n_ma, p_exit):
    ind = indicators(df, n_vol, p_vol, n_ma, p_exit)
    close = df["close"]

    entries = (
        (ind["vol_pct_rank"] < p_vol)
        & (close < ind["ma"])
        & (close > ind["min_prev_n_vol"])
    )

    exits = (close > ind["ma"]) | (ind["vol_pct_rank"] > p_exit)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits