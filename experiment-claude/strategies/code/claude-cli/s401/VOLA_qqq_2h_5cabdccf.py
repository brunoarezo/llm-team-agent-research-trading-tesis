import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (10, 60, "int"),
    "pct_thr": (0.10, 0.60, "float"),
    "persist_bars": (1, 8, "int"),
    "trend_ma": (50, 300, "int"),
    "hold_bars": (10, 60, "int"),
}


def indicators(df, vol_window, pct_thr, persist_bars, trend_ma, hold_bars):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    sigma = log_ret.rolling(window=vol_window, min_periods=vol_window).std()

    sigma_pct_rank = sigma.rolling(window=250, min_periods=50).apply(
        lambda x: (x.iloc[-1] <= x).mean() if len(x.dropna()) > 0 else np.nan,
        raw=False,
    )

    sigma_median_250 = sigma.rolling(window=250, min_periods=50).median()

    sma_trend = close.rolling(window=trend_ma, min_periods=trend_ma).mean()

    compressed = (sigma_pct_rank <= pct_thr).astype(float)
    persistent_compressed = (
        compressed.rolling(window=persist_bars, min_periods=persist_bars).sum()
        >= persist_bars
    ).astype(float)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["sigma"] = sigma
    out["sigma_pct_rank"] = sigma_pct_rank
    out["sigma_median_250"] = sigma_median_250
    out["sma_trend"] = sma_trend
    out["compressed"] = compressed
    out["persistent_compressed"] = persistent_compressed

    return out


def generate_signals(df, vol_window, pct_thr, persist_bars, trend_ma, hold_bars):
    ind = indicators(df, vol_window, pct_thr, persist_bars, trend_ma, hold_bars)
    close = df["close"]

    trend_intact = close > ind["sma_trend"]

    entry_condition = (
        (ind["persistent_compressed"] > 0)
        & trend_intact
        & ind["sigma"].notna()
        & ind["sma_trend"].notna()
        & ind["sigma_pct_rank"].notna()
    )

    entries = entry_condition.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    sigma_vals = ind["sigma"].values
    sigma_median_vals = ind["sigma_median_250"].values
    close_vals = close.values
    sma_vals = ind["sma_trend"].values
    entries_vals = entries.values

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                entry_idx = i
        else:
            vol_expanded = (
                not np.isnan(sigma_vals[i])
                and not np.isnan(sigma_median_vals[i])
                and sigma_vals[i] > sigma_median_vals[i]
            )
            held_long_enough = (i - entry_idx) >= hold_bars
            trend_broken = (
                not np.isnan(sma_vals[i]) and close_vals[i] < sma_vals[i]
            )

            if vol_expanded or held_long_enough or trend_broken:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits