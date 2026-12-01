import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (7, 30, "int"),
    "k_exp": (1.2, 3.0, "float"),
    "close_pos_max": (0.2, 0.5, "float"),
    "stop_atr": (0.5, 2.5, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n_atr, k_exp, close_pos_max, stop_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR calculado hasta la barra anterior (excluye la barra actual)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean().shift(1)

    bar_range = high - low
    range_ratio = bar_range / atr

    close_pos = (close - low) / bar_range.replace(0, np.nan)

    is_bearish = close < open_
    range_expansion = range_ratio > k_exp
    lower_third_close = close_pos < close_pos_max

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["range_ratio"] = range_ratio
    out["close_pos"] = close_pos
    out["is_bearish"] = is_bearish.astype(float)
    out["range_expansion"] = range_expansion.astype(float)
    out["lower_third_close"] = lower_third_close.astype(float)

    return out


def generate_signals(df, n_atr, k_exp, close_pos_max, stop_atr, hold_max):
    ind = indicators(df, n_atr, k_exp, close_pos_max, stop_atr, hold_max)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    entry_signal = (
        (ind["range_expansion"] > 0)
        & (ind["is_bearish"] > 0)
        & (ind["lower_third_close"] > 0)
        & ind["bar_range"].gt(0)
        & ind["atr"].notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_close = close.values
    entry_high = high.values
    entry_low = low.values
    atr_vals = ind["atr"].values
    entry_sig_vals = entry_signal.values
    close_vals = close.values

    in_position = False
    entry_idx = -1
    entry_bar_low = np.nan
    entry_bar_mid = np.nan
    entry_atr = np.nan

    i = 0
    while i < n:
        if not in_position:
            if entry_sig_vals[i]:
                entries.iat[i] = True
                in_position = True
                entry_idx = i
                entry_bar_low = entry_low[i]
                entry_bar_mid = (entry_high[i] + entry_low[i]) / 2.0
                entry_atr = atr_vals[i]
        else:
            bars_held = i - entry_idx
            target_hit = close_vals[i] > entry_bar_mid
            stop_hit = (
                not np.isnan(entry_atr)
                and close_vals[i] < (entry_bar_low - stop_atr * entry_atr)
            )
            time_hit = bars_held >= hold_max

            if target_hit or stop_hit or time_hit:
                exits.iat[i] = True
                in_position = False
                entry_idx = -1
                entry_bar_low = np.nan
                entry_bar_mid = np.nan
                entry_atr = np.nan
        i += 1

    return entries, exits