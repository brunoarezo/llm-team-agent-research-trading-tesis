import numpy as np
import pandas as pd

PARAM_SPACE = {
    "drop_bars": (3, 15, "int"),
    "drop_sigma": (1.0, 3.5, "float"),
    "hold_max": (10, 80, "int"),
    "sma_trend": (200, 500, "int"),
    "sma_exit": (10, 40, "int"),
}


def indicators(df, drop_bars, drop_sigma, hold_max, sma_trend, sma_exit):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret1 = close.pct_change()
    vol100 = ret1.rolling(100, min_periods=100).std()

    cum_ret_drop = close.pct_change(periods=drop_bars)

    thresh_entry = -drop_sigma * vol100 * np.sqrt(drop_bars)

    roll_high = high.rolling(drop_bars, min_periods=drop_bars).max()
    roll_low = low.rolling(drop_bars, min_periods=drop_bars).min()
    range_width = (roll_high - roll_low).replace(0, np.nan)
    close_pos_in_range = (close - roll_low) / range_width

    sma_trend_line = close.rolling(sma_trend, min_periods=sma_trend).mean()
    sma_exit_line = close.rolling(sma_exit, min_periods=sma_exit).mean()

    out = pd.DataFrame(index=df.index)
    out["ret1"] = ret1
    out["vol100"] = vol100
    out["cum_ret_drop"] = cum_ret_drop
    out["thresh_entry"] = thresh_entry
    out["close_pos_in_range"] = close_pos_in_range
    out["sma_trend_line"] = sma_trend_line
    out["sma_exit_line"] = sma_exit_line
    return out


def generate_signals(df, drop_bars, drop_sigma, hold_max, sma_trend, sma_exit):
    ind = indicators(df, drop_bars, drop_sigma, hold_max, sma_trend, sma_exit)
    close = df["close"]

    panic_drop = ind["cum_ret_drop"] < ind["thresh_entry"]
    lower_third = ind["close_pos_in_range"] <= (1.0 / 3.0)
    uptrend_regime = close > ind["sma_trend_line"]

    valid_data = (
        ind["cum_ret_drop"].notna()
        & ind["thresh_entry"].notna()
        & ind["close_pos_in_range"].notna()
        & ind["sma_trend_line"].notna()
    )

    entries = panic_drop & lower_third & uptrend_regime & valid_data
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())

    close_arr = close.to_numpy()
    sma_exit_arr = ind["sma_exit_line"].to_numpy()
    vol100_arr = ind["vol100"].to_numpy()

    for i in entry_idx:
        entry_close = close_arr[i]
        entry_sma_exit = sma_exit_arr[i]
        entry_vol = vol100_arr[i]

        loss_cut_thresh = -2.0 * drop_sigma * entry_vol * np.sqrt(hold_max) if not np.isnan(entry_vol) else np.nan

        last_idx = min(i + hold_max, n - 1)
        exit_pos = last_idx  # default: time-based exit

        for j in range(i + 1, last_idx + 1):
            normalized = (not np.isnan(entry_sma_exit)) and (close_arr[j] > entry_sma_exit)

            cum_ret_since_entry = (close_arr[j] / entry_close) - 1.0
            stop_hit = (not np.isnan(loss_cut_thresh)) and (cum_ret_since_entry < loss_cut_thresh)

            if normalized or stop_hit:
                exit_pos = j
                break

        if exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits