import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (5, 30, "int"),
    "n_rank": (50, 250, "int"),
    "pct_vol": (0.3, 0.9, "float"),
    "n_ma": (10, 100, "int"),
}


def indicators(df, n_vol, n_rank, pct_vol, n_ma):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    vol_n = log_ret.rolling(window=n_vol, min_periods=n_vol).std()

    vol_rank = vol_n.rolling(window=n_rank, min_periods=n_rank).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    )

    ma_n = close.rolling(window=n_ma, min_periods=n_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["vol_n"] = vol_n
    out["vol_rank"] = vol_rank
    out["ma_n"] = ma_n
    out["calm"] = vol_rank < pct_vol
    out["above_ma"] = close > ma_n

    return out


def generate_signals(df, n_vol, n_rank, pct_vol, n_ma):
    ind = indicators(df, n_vol, n_rank, pct_vol, n_ma)

    calm = ind["calm"]
    above_ma = ind["above_ma"]
    expanded = ~calm
    below_ma = ~above_ma

    valid = ind["vol_rank"].notna() & ind["ma_n"].notna()

    entries = (calm & above_ma & valid).fillna(False)
    exits = ((expanded | below_ma) & valid).fillna(False)

    entries = entries.reindex(df.index, fill_value=False)
    exits = exits.reindex(df.index, fill_value=False)

    return entries, exits