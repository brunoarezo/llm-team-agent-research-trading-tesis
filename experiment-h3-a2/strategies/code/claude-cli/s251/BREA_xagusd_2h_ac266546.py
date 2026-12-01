import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_breakout": (10, 60, "int"),
    "m_volume_mult": (1.0, 3.5, "float"),
    "n_exit": (3, 20, "int"),
    "atr_period": (5, 30, "int"),
    "atr_mult": (1.5, 6.0, "float"),
}


def indicators(df, n_breakout, m_volume_mult, n_exit, atr_period, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_close = close.shift(1)

    donchian_high = prev_high.rolling(window=n_breakout, min_periods=n_breakout).max()
    donchian_low_exit = prev_low.rolling(window=n_exit, min_periods=n_exit).min()

    vol_avg = volume.shift(1).rolling(window=n_breakout, min_periods=n_breakout).mean()
    vol_ratio = volume / vol_avg

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["atr"] = atr
    out["atr_stop_distance"] = atr * atr_mult
    return out


def generate_signals(df, n_breakout, m_volume_mult, n_exit, atr_period, atr_mult):
    ind = indicators(df, n_breakout, m_volume_mult, n_exit, atr_period, atr_mult)
    close = df["close"]

    breakout_cond = close > ind["donchian_high"]
    volume_cond = ind["vol_ratio"] > m_volume_mult
    entries = (breakout_cond & volume_cond).fillna(False)

    exit_channel_cond = close < ind["donchian_low_exit"]

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_channel_arr = exit_channel_cond.to_numpy()
    close_arr = close.to_numpy()
    atr_stop_dist_arr = ind["atr_stop_distance"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    in_position = False
    entry_price = np.nan
    stop_price = np.nan

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                entry_price = close_arr[i]
                dist = atr_stop_dist_arr[i]
                stop_price = entry_price - dist if not np.isnan(dist) else -np.inf
        else:
            hit_channel_exit = bool(exit_channel_arr[i])
            hit_atr_stop = close_arr[i] < stop_price
            if hit_channel_exit or hit_atr_stop:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                stop_price = np.nan

    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits