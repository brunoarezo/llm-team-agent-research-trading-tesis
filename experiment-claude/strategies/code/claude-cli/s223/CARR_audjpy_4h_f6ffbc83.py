import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_slow": (60, 200, "int"),
    "n_fast": (10, 40, "int"),
    "vol_n": (10, 40, "int"),
    "vol_entry_pct": (0.55, 0.85, "float"),
    "hold_max": (30, 100, "int"),
}


def _rolling_percentile_rank(series, window):
    def _rank_last(x):
        last = x[-1]
        return (x <= last).sum() / len(x)

    return series.rolling(window=window, min_periods=window).apply(_rank_last, raw=True)


def indicators(df, n_slow, n_fast, vol_n, vol_entry_pct, hold_max):
    close = df["close"]

    sma_slow = close.rolling(window=n_slow, min_periods=n_slow).mean()
    sma_fast = close.rolling(window=n_fast, min_periods=n_fast).mean()

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(window=vol_n, min_periods=vol_n).std()

    vol_pct_rank = _rolling_percentile_rank(realized_vol, 250)

    exit_vol_pct = 0.90

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["sma_fast"] = sma_fast
    out["realized_vol"] = realized_vol
    out["vol_pct_rank"] = vol_pct_rank
    out["trend_up_slow"] = (close > sma_slow).astype(float)
    out["trend_up_fast"] = (close > sma_fast).astype(float)
    out["vol_below_entry_pct"] = (vol_pct_rank < vol_entry_pct).astype(float)
    out["vol_above_exit_pct"] = (vol_pct_rank > exit_vol_pct).astype(float)

    return out


def generate_signals(df, n_slow, n_fast, vol_n, vol_entry_pct, hold_max):
    close = df["close"]

    sma_slow = close.rolling(window=n_slow, min_periods=n_slow).mean()
    sma_fast = close.rolling(window=n_fast, min_periods=n_fast).mean()

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(window=vol_n, min_periods=vol_n).std()
    vol_pct_rank = _rolling_percentile_rank(realized_vol, 250)

    exit_vol_pct = 0.90

    trend_slow_up = close > sma_slow
    trend_fast_up = close > sma_fast
    vol_ok_entry = vol_pct_rank < vol_entry_pct
    vol_high_exit = vol_pct_rank > exit_vol_pct

    raw_entry_cond = trend_slow_up & trend_fast_up & vol_ok_entry
    raw_entry_cond = raw_entry_cond.fillna(False)

    raw_exit_cond = (~trend_fast_up) | vol_high_exit
    raw_exit_cond = raw_exit_cond.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if not in_position:
            if raw_entry_cond.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if raw_exit_cond.iloc[i] or bars_in_position >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0

    return entries, exits