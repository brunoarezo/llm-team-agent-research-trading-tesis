import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (10, 30, "int"),
    "rank_window": (60, 250, "int"),
    "pct_in": (0.2, 0.5, "float"),
    "pct_out": (0.55, 0.85, "float"),
    "trend_window": (50, 150, "int"),
}


def indicators(df, vol_window, rank_window, pct_in, pct_out, trend_window):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    rv = log_ret.rolling(vol_window).std()

    def rolling_pct_rank(s, window):
        def _pct(x):
            if np.isnan(x.iloc[-1]):
                return np.nan
            valid = x.dropna()
            if len(valid) < 2:
                return np.nan
            last = valid.iloc[-1]
            return (valid < last).sum() / (len(valid) - 1) if len(valid) > 1 else np.nan

        return s.rolling(window, min_periods=max(5, window // 4)).apply(_pct, raw=False)

    pct_rv = rolling_pct_rank(rv, rank_window)
    sma_trend = close.rolling(trend_window).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["rv"] = rv
    out["pct_rv"] = pct_rv
    out["sma_trend"] = sma_trend
    out["pct_in"] = pct_in
    out["pct_out"] = pct_out
    return out


def generate_signals(df, vol_window, rank_window, pct_in, pct_out, trend_window):
    ind = indicators(df, vol_window, rank_window, pct_in, pct_out, trend_window)

    pct_rv_prev = ind["pct_rv"].shift(1)
    close_prev = df["close"].shift(1)
    sma_prev = ind["sma_trend"].shift(1)

    above_trend = close_prev > sma_prev
    below_trend = close_prev < sma_prev

    entries = (pct_rv_prev < pct_in) & above_trend
    exits = (pct_rv_prev > pct_out) | below_trend

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits