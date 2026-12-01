import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "lookback": (30, 200, "int"),
    "pct_low": (0.05, 0.4, "float"),
    "trend_n": (20, 100, "int"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, atr_n, lookback, pct_low, trend_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    realized_range = atr / close

    rr_pct_rank = realized_range.rolling(lookback, min_periods=lookback).apply(
        lambda x: (x < x[-1]).mean(), raw=True
    )
    rr_median = realized_range.rolling(lookback, min_periods=lookback).median()

    trend_ma = close.rolling(trend_n, min_periods=trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["realized_range"] = realized_range
    out["rr_pct_rank"] = rr_pct_rank
    out["rr_median"] = rr_median
    out["trend_ma"] = trend_ma
    out["pct_low_threshold"] = pct_low
    return out


def generate_signals(df, atr_n, lookback, pct_low, trend_n, hold_bars):
    ind = indicators(df, atr_n, lookback, pct_low, trend_n, hold_bars)

    close = df["close"]
    realized_range = ind["realized_range"]
    rr_pct_rank = ind["rr_pct_rank"]
    rr_median = ind["rr_median"]
    trend_ma = ind["trend_ma"]

    valid = realized_range.notna() & rr_pct_rank.notna() & trend_ma.notna()

    entries = valid & (rr_pct_rank <= pct_low) & (close > trend_ma)

    vol_normalized = realized_range.notna() & rr_median.notna() & (realized_range >= rr_median)

    entries = entries.fillna(False)
    vol_normalized = vol_normalized.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.values)[0]
    vol_norm_vals = vol_normalized.values

    for idx in entry_idx:
        exit_idx = min(idx + hold_bars, n - 1)
        early_exit_idx = None
        start = idx + 1
        end = min(idx + hold_bars, n - 1)
        for j in range(start, end + 1):
            if vol_norm_vals[j]:
                early_exit_idx = j
                break
        final_idx = early_exit_idx if early_exit_idx is not None else exit_idx
        if final_idx < n:
            exits.iloc[final_idx] = True

    return entries, exits