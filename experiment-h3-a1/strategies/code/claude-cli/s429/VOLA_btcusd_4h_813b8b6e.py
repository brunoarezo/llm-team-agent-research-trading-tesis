import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_win": (8, 60, "int"),
    "rank_win": (150, 900, "int"),
    "vol_pct": (20, 60, "float"),
    "exit_pct": (55, 90, "float"),
    "slow_ma": (80, 220, "int"),
}


def indicators(df, vol_win, rank_win, vol_pct, exit_pct, slow_ma):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    rv = log_ret.rolling(vol_win).std()

    rv_rank = rv.rolling(rank_win).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1] * 100.0,
        raw=False,
    )

    slow_mean = close.rolling(slow_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["rv"] = rv
    out["rv_rank"] = rv_rank
    out["slow_mean"] = slow_mean
    out["vol_pct_thr"] = vol_pct
    out["exit_pct_thr"] = exit_pct
    return out


def generate_signals(df, vol_win, rank_win, vol_pct, exit_pct, slow_ma):
    ind = indicators(df, vol_win, rank_win, vol_pct, exit_pct, slow_ma)
    close = df["close"]

    rv_rank = ind["rv_rank"]
    slow_mean = ind["slow_mean"]

    cheap_vol = rv_rank < vol_pct
    trend_up = close > slow_mean
    entries = (cheap_vol & trend_up).fillna(False)

    expensive_vol = rv_rank > exit_pct
    trend_down = close < slow_mean
    exits = (expensive_vol | trend_down).fillna(False)

    return entries, exits