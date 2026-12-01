import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (10, 80, "int"),
    "vol_pct": (60, 95, "float"),
    "vol_decay_bars": (2, 15, "int"),
    "hold_bars": (4, 30, "int"),
}


def _realized_vol(df, vol_lookback):
    log_ret = np.log(df["close"] / df["close"].shift(1))
    rv = log_ret.rolling(vol_lookback).std()
    return rv


def indicators(df, vol_lookback, vol_pct, vol_decay_bars, hold_bars):
    rv = _realized_vol(df, vol_lookback)

    rv_percentile_rank = rv.rolling(250).apply(
        lambda x: (x < x.iloc[-1]).sum() / len(x) * 100.0, raw=False
    )
    rv_threshold = rv.rolling(250).quantile(vol_pct / 100.0)
    rv_median = rv.rolling(250).median()
    rv_prev_decay = rv.shift(vol_decay_bars)
    close_rising = df["close"] > df["close"].shift(1)

    out = pd.DataFrame(index=df.index)
    out["rv"] = rv
    out["rv_percentile_rank"] = rv_percentile_rank
    out["rv_threshold"] = rv_threshold
    out["rv_median"] = rv_median
    out["rv_prev_decay"] = rv_prev_decay
    out["close_rising"] = close_rising.astype(float)
    out["high_vol_regime"] = (rv > rv_threshold).astype(float)
    out["vol_decaying"] = (rv < rv_prev_decay).astype(float)

    return out


def generate_signals(df, vol_lookback, vol_pct, vol_decay_bars, hold_bars):
    ind = indicators(df, vol_lookback, vol_pct, vol_decay_bars, hold_bars)

    rv = ind["rv"]
    rv_threshold = ind["rv_threshold"]
    rv_prev_decay = ind["rv_prev_decay"]
    rv_median = ind["rv_median"]
    close_rising = df["close"] > df["close"].shift(1)

    high_vol_regime = rv > rv_threshold
    vol_decaying = rv < rv_prev_decay

    valid = rv.notna() & rv_threshold.notna() & rv_prev_decay.notna() & rv_median.notna()

    entry_condition = valid & high_vol_regime & vol_decaying & close_rising

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entry_arr = entry_condition.values
    rv_arr = rv.values
    rv_median_arr = rv_median.values
    n = len(df)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_position += 1
            vol_premium_exhausted = (
                not np.isnan(rv_arr[i]) and not np.isnan(rv_median_arr[i])
                and rv_arr[i] < rv_median_arr[i]
            )
            if bars_in_position >= hold_bars or vol_premium_exhausted:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits