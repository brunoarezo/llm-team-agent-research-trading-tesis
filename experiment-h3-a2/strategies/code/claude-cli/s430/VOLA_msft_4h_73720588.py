import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (10, 40, "int"),
    "rank_window": (100, 400, "int"),
    "entry_rank": (0.2, 0.4, "float"),
    "exit_rank": (0.6, 0.8, "float"),
    "trend_ma": (50, 200, "int"),
}


def indicators(df, vol_window, rank_window, entry_rank, exit_rank, trend_ma):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    rv = log_ret.rolling(window=vol_window, min_periods=vol_window).std()

    rv_rank = rv.rolling(window=rank_window, min_periods=rank_window).apply(
        lambda x: (x.rank(pct=True).iloc[-1]) if not np.isnan(x.iloc[-1]) else np.nan,
        raw=False,
    )

    trend_mean = close.rolling(window=trend_ma, min_periods=trend_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["rv"] = rv
    out["rv_rank"] = rv_rank
    out["trend_ma_value"] = trend_mean
    return out


def generate_signals(df, vol_window, rank_window, entry_rank, exit_rank, trend_ma):
    ind = indicators(df, vol_window, rank_window, entry_rank, exit_rank, trend_ma)

    rv_rank = ind["rv_rank"].shift(1)
    trend_mean = ind["trend_ma_value"].shift(1)
    prev_close = df["close"].shift(1)

    valid = rv_rank.notna() & trend_mean.notna() & prev_close.notna()

    uptrend = prev_close > trend_mean
    downtrend = prev_close < trend_mean

    entries = valid & (rv_rank <= entry_rank) & uptrend
    exits = valid & ((rv_rank >= exit_rank) | downtrend)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits