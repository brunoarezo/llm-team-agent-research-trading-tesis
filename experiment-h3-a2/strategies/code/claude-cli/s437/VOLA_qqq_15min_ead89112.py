import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_window": (12, 48, "int"),
    "pct_lookback": (240, 1920, "int"),
    "vol_pct": (0.2, 0.6, "float"),
    "trend_ma": (50, 400, "int"),
    "hold_bars": (6, 39, "int"),
}


def indicators(df, vol_window, pct_lookback, vol_pct, trend_ma, hold_bars):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    realized_vol = log_ret.rolling(window=vol_window, min_periods=vol_window).std()

    vol_rank_pct = realized_vol.rolling(
        window=pct_lookback, min_periods=pct_lookback
    ).rank(pct=True)

    panic_threshold = 0.90
    panic_flag = (vol_rank_pct > panic_threshold).astype(float)

    sma_trend = close.rolling(window=trend_ma, min_periods=trend_ma).mean()
    above_trend = (close > sma_trend).astype(float)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_vol"] = realized_vol
    out["vol_rank_pct"] = vol_rank_pct
    out["panic_flag"] = panic_flag
    out["sma_trend"] = sma_trend
    out["above_trend"] = above_trend

    return out


def generate_signals(df, vol_window, pct_lookback, vol_pct, trend_ma, hold_bars):
    ind = indicators(df, vol_window, pct_lookback, vol_pct, trend_ma, hold_bars)

    close = df["close"]
    quiet_tape = ind["vol_rank_pct"] <= vol_pct
    trend_ok = close > ind["sma_trend"]

    valid = ind["vol_rank_pct"].notna() & ind["sma_trend"].notna()

    entry_condition = quiet_tape & trend_ok & valid

    panic_exit = ind["vol_rank_pct"] > 0.90
    trend_break = close < ind["sma_trend"]
    early_exit_condition = (panic_exit | trend_break) & valid

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_cond_arr = entry_condition.to_numpy()
    early_exit_arr = early_exit_condition.to_numpy()

    in_position = False
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if bars_held >= hold_bars or early_exit_arr[i]:
                exits[i] = True
                in_position = False
                entry_idx = -1
            continue

        # not in position: check entry signal from previous bar's close
        if i > 0 and entry_cond_arr[i - 1]:
            entries[i] = True
            in_position = True
            entry_idx = i

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s