import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (20, 300, "int"),
    "vol_len": (10, 80, "int"),
    "vol_pct_max": (0.3, 0.9, "float"),
    "vol_pct_exit": (0.6, 0.99, "float"),
}


def indicators(df, trend_len, vol_len, vol_pct_max, vol_pct_exit):
    close = df["close"]

    sma_trend = close.rolling(trend_len, min_periods=trend_len).mean()

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_len, min_periods=vol_len).std()

    window = 500
    min_hist = max(vol_len, 20)
    vol_pct_rank = realized_vol.rolling(window, min_periods=min_hist).apply(
        lambda x: (x.iloc[:-1] < x.iloc[-1]).mean() if len(x) > 1 else np.nan,
        raw=False,
    )

    above_trend = close > sma_trend

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["realized_vol"] = realized_vol
    out["vol_pct_rank"] = vol_pct_rank
    out["above_trend"] = above_trend
    out["vol_pct_max"] = vol_pct_max
    out["vol_pct_exit"] = vol_pct_exit
    return out


def generate_signals(df, trend_len, vol_len, vol_pct_max, vol_pct_exit):
    ind = indicators(df, trend_len, vol_len, vol_pct_max, vol_pct_exit)

    above_trend = ind["above_trend"]
    vol_pct_rank = ind["vol_pct_rank"]

    valid = above_trend.notna() & vol_pct_rank.notna()

    entries = valid & above_trend & (vol_pct_rank < vol_pct_max)
    exits = valid & ((vol_pct_rank > vol_pct_exit) | (~above_trend))

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits