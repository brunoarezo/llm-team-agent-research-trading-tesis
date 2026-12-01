import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_lookback": (30, 300, "int"),
    "vol_max_pct": (0.3, 0.7, "float"),
    "ma_len": (50, 400, "int"),
    "hold_bars": (6, 60, "int"),
    "exit_vol_pct": (0.8, 0.98, "float"),
}


def _realized_vol(close, vol_lookback):
    log_ret = np.log(close / close.shift(1))
    return log_ret.rolling(vol_lookback).std()


def _rolling_percentile_rank(series, window=500):
    def rank_last(x):
        x = x[~np.isnan(x)]
        if len(x) == 0:
            return np.nan
        last = x[-1]
        return (x <= last).sum() / len(x)

    return series.rolling(window, min_periods=window).apply(rank_last, raw=True)


def indicators(df, vol_lookback, vol_max_pct, ma_len, hold_bars, exit_vol_pct):
    close = df["close"]

    rvol = _realized_vol(close, vol_lookback)
    rvol_pct_rank = _rolling_percentile_rank(rvol, window=500)
    ma = close.rolling(ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = rvol
    out["rvol_percentile_rank"] = rvol_pct_rank
    out["ma"] = ma
    out["close_above_ma"] = close > ma
    out["vol_below_entry_threshold"] = rvol_pct_rank < vol_max_pct
    out["vol_above_exit_threshold"] = rvol_pct_rank > exit_vol_pct
    return out


def generate_signals(df, vol_lookback, vol_max_pct, ma_len, hold_bars, exit_vol_pct):
    ind = indicators(df, vol_lookback, vol_max_pct, ma_len, hold_bars, exit_vol_pct)

    entry_condition = (
        ind["vol_below_entry_threshold"].fillna(False)
        & ind["close_above_ma"].fillna(False)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    vol_exit_trigger = ind["vol_above_exit_threshold"].fillna(False).to_numpy()
    entry_cond_arr = entry_condition.to_numpy()

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if entry_cond_arr[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if bars_in_trade >= hold_bars or vol_exit_trigger[i]:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits