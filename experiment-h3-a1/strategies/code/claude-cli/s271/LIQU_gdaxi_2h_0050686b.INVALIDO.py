import numpy as np
import pandas as pd

PARAM_SPACE = {
    "drop_n": (3, 12, "int"),
    "k_drop": (1.0, 4.0, "float"),
    "vol_n": (10, 40, "int"),
    "k_vol": (1.2, 3.5, "float"),
}


def indicators(df, drop_n, k_drop, vol_n, k_vol):
    close = df["close"]
    volume = df["volume"]

    returns = close.pct_change()
    ret_std = returns.rolling(vol_n).std()

    cum_drop = close.pct_change(drop_n)

    vol_mean = volume.rolling(vol_n).mean()

    roll_min_close = close.rolling(drop_n).min()
    is_new_low = close <= roll_min_close

    idx_of_min = close.rolling(drop_n).apply(lambda x: np.argmin(x), raw=True)
    vol_at_min = volume.rolling(drop_n).apply(
        lambda x: x.iloc[int(np.argmin(x.values))] if len(x) == drop_n else np.nan,
        raw=False,
    )

    vol_window_sum = volume.rolling(drop_n).sum()
    vol_window_mean_ref = vol_window_sum / drop_n

    threshold = -k_drop * ret_std

    exit_ma = close.rolling(vol_n).mean()

    out = pd.DataFrame(index=df.index)
    out["cum_drop"] = cum_drop
    out["drop_threshold"] = threshold
    out["vol_mean"] = vol_mean
    out["vol_window_mean_ref"] = vol_window_mean_ref
    out["k_vol_threshold"] = k_vol * vol_mean
    out["is_new_low"] = is_new_low.astype(float)
    out["vol_at_min"] = vol_at_min
    out["current_vol"] = volume
    out["exit_ma"] = exit_ma
    return out


def generate_signals(df, drop_n, k_drop, vol_n, k_vol):
    close = df["close"]
    volume = df["volume"]

    ind = indicators(df, drop_n, k_drop, vol_n, k_vol)

    cum_drop_prev = ind["cum_drop"].shift(1)
    threshold_prev = ind["drop_threshold"].shift(1)
    vol_window_mean_ref_prev = ind["vol_window_mean_ref"].shift(1)
    k_vol_threshold_prev = ind["k_vol_threshold"].shift(1)

    fall_condition = cum_drop_prev < threshold_prev

    high_tick_activity = vol_window_mean_ref_prev > k_vol_threshold_prev

    last_bar_not_new_low = ind["is_new_low"].shift(1) == 0.0

    last_bar_vol_below_min_vol = ind["current_vol"].shift(1) < ind["vol_at_min"].shift(1)

    entries = (
        fall_condition
        & high_tick_activity
        & last_bar_not_new_low
        & last_bar_vol_below_min_vol
    )

    entries = entries.fillna(False)

    exit_ma_prev = ind["exit_ma"].shift(1)
    close_prev = close.shift(1)
    exits = (close_prev > exit_ma_prev).fillna(False)

    return entries, exits