import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_debilidad": (0.3, 2.5, "float"),
    "n_vol": (10, 60, "int"),
}


def _session_last_bar_mask(df):
    dates = df.index.normalize()
    next_dates = dates.to_series().shift(-1)
    next_dates.iloc[-1] = pd.NaT
    is_last = (next_dates.values != dates.values)
    return pd.Series(is_last, index=df.index)


def _session_first_bar_mask(df):
    dates = df.index.normalize()
    prev_dates = dates.to_series().shift(1)
    prev_dates.iloc[0] = pd.NaT
    is_first = (prev_dates.values != dates.values)
    return pd.Series(is_first, index=df.index)


def indicators(df, k_debilidad, n_vol):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    is_last = _session_last_bar_mask(df)

    bar_return = (close - open_) / open_

    last_bar_return = bar_return.where(is_last)
    last_bar_return_ffill = last_bar_return.ffill()

    vol_last_bar = last_bar_return_ffill.rolling(window=n_vol, min_periods=n_vol).std()
    vol_last_bar_prev = vol_last_bar.shift(1)

    weak_close_threshold = -k_debilidad * vol_last_bar_prev

    rng = (high - low).replace(0, np.nan)
    midpoint_position = (close - low) / rng

    out = pd.DataFrame(index=df.index)
    out["is_last_bar"] = is_last
    out["bar_return"] = bar_return
    out["vol_last_bar_prev"] = vol_last_bar_prev
    out["weak_close_threshold"] = weak_close_threshold
    out["midpoint_position"] = midpoint_position
    return out


def generate_signals(df, k_debilidad, n_vol):
    ind = indicators(df, k_debilidad, n_vol)

    is_last = ind["is_last_bar"]
    is_first = _session_first_bar_mask(df)

    weak_return = ind["bar_return"] < ind["weak_close_threshold"]
    below_midpoint = ind["midpoint_position"] < 0.5

    weak_return = weak_return.fillna(False)
    below_midpoint = below_midpoint.fillna(False)

    entries = is_last & weak_return & below_midpoint
    exits = is_first.copy()
    exits.iloc[0] = False

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits