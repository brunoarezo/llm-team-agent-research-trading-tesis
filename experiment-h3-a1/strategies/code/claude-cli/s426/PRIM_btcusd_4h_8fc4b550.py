import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (20, 250, "int"),
    "vol_len": (10, 80, "int"),
    "vol_hist": (200, 1200, "int"),
    "vol_pct_max": (0.5, 0.95, "float"),
    "vol_pct_exit": (0.6, 0.98, "float"),
}


def indicators(df, trend_len, vol_len, vol_hist, vol_pct_max, vol_pct_exit):
    close = df["close"]

    sma = close.rolling(trend_len, min_periods=trend_len).mean()

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_len, min_periods=vol_len).std()

    def rolling_percentile(series, window):
        n = len(series)
        out = np.full(n, np.nan)
        values = series.values
        min_p = max(window // 5, 10)
        for i in range(n):
            if np.isnan(values[i]):
                continue
            start = max(0, i - window + 1)
            hist = values[start:i + 1]
            hist = hist[~np.isnan(hist)]
            if hist.size < min_p:
                continue
            out[i] = (hist <= hist[-1]).sum() / hist.size
        return pd.Series(out, index=series.index)

    vol_percentile = rolling_percentile(realized_vol, vol_hist)

    above_trend = close > sma

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["realized_vol"] = realized_vol
    out["vol_percentile"] = vol_percentile
    out["above_trend"] = above_trend.astype(float)
    out["vol_pct_max"] = vol_pct_max
    out["vol_pct_exit"] = vol_pct_exit
    return out


def generate_signals(df, trend_len, vol_len, vol_hist, vol_pct_max, vol_pct_exit):
    ind = indicators(df, trend_len, vol_len, vol_hist, vol_pct_max, vol_pct_exit)

    above_trend = ind["above_trend"] > 0.5
    vol_pct = ind["vol_percentile"]

    valid = vol_pct.notna() & ind["sma"].notna()

    entry_cond = valid & above_trend & (vol_pct < vol_pct_max)
    exit_cond = valid & ((vol_pct > vol_pct_exit) | (~above_trend))

    entries = entry_cond.fillna(False)
    exits = exit_cond.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits