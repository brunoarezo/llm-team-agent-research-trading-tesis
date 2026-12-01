import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_sigma": (0.2, 2.5, "float"),
    "vol_n": (10, 60, "int"),
    "ma_n": (100, 700, "int"),
    "hold_bars": (1, 4, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _european_close_window(index):
    hours = index.hour
    return (hours >= 15) & (hours < 16)


def indicators(df, k_sigma, vol_n, ma_n, hold_bars, stop_atr):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    bar_return = close / open_ - 1.0

    hourly_ret = close.pct_change()
    roll_std = hourly_ret.rolling(window=vol_n, min_periods=vol_n).std()

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    is_eu_close_window = pd.Series(_european_close_window(df.index), index=df.index)

    weak_close_signal = (bar_return < 0) & (bar_return.abs() > (k_sigma * roll_std))
    uptrend_regime = close > ma

    out = pd.DataFrame(
        {
            "bar_return": bar_return,
            "roll_std": roll_std,
            "ma": ma,
            "atr14": atr14,
            "is_eu_close_window": is_eu_close_window.astype(float),
            "weak_close_signal": weak_close_signal.astype(float),
            "uptrend_regime": uptrend_regime.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_sigma, vol_n, ma_n, hold_bars, stop_atr):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    n = len(df)
    idx = df.index

    bar_return = close / open_ - 1.0
    hourly_ret = close.pct_change()
    roll_std = hourly_ret.rolling(window=vol_n, min_periods=vol_n).std()
    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    is_eu_close_window = pd.Series(_european_close_window(idx), index=idx)

    valid = roll_std.notna() & ma.notna() & atr14.notna()

    condition = (
        is_eu_close_window
        & (bar_return < 0)
        & (bar_return.abs() > (k_sigma * roll_std))
        & (close > ma)
        & valid
    )

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    close_vals = close.values
    atr_vals = atr14.values
    cond_vals = condition.values

    in_position = False
    entry_price = np.nan
    entry_pos = -1
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_pos
            hit_stop = (not math.isnan(stop_level)) and (close_vals[i] < stop_level)
            time_exit = bars_held >= hold_bars
            if hit_stop or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_pos = -1
                stop_level = np.nan

        if (not in_position) and cond_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_price = close_vals[i]
            entry_pos = i
            atr_here = atr_vals[i]
            if not math.isnan(atr_here):
                stop_level = entry_price - stop_atr * atr_here
            else:
                stop_level = np.nan

    return entries, exits