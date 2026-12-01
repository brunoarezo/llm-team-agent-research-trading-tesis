import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_sigma": (1.0, 3.5, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "tend_n": (30, 200, "int"),
    "target_atr": (0.5, 3.0, "float"),
    "max_bars": (4, 40, "int"),
}


def indicators(df, drop_sigma, vol_mult, tend_n, target_atr, max_bars):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    ret_n = 20
    vol_n = 20
    atr_n = 14
    stop_atr = target_atr

    bar_ret = close / open_ - 1.0

    ret_std = bar_ret.rolling(ret_n, min_periods=ret_n).std()
    ret_std_prev = ret_std.shift(1)

    drop_threshold = -drop_sigma * ret_std_prev

    vol_median = volume.rolling(vol_n, min_periods=vol_n).median()
    vol_median_prev = vol_median.shift(1)
    vol_ratio = volume / vol_median_prev

    bar_range = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / bar_range

    sma_tend = close.rolling(tend_n, min_periods=tend_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    hour = df.index.hour + df.index.minute / 60.0

    out = pd.DataFrame(index=df.index)
    out["bar_ret"] = bar_ret
    out["ret_std_prev"] = ret_std_prev
    out["drop_threshold"] = drop_threshold
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["sma_tend"] = sma_tend
    out["atr"] = atr
    out["hour"] = hour
    out["target_atr_mult"] = target_atr
    out["stop_atr_mult"] = stop_atr
    out["max_bars_param"] = max_bars

    return out


def generate_signals(df, drop_sigma, vol_mult, tend_n, target_atr, max_bars):
    ind = indicators(df, drop_sigma, vol_mult, tend_n, target_atr, max_bars)

    open_ = df["open"]
    close = df["close"]
    low = df["low"]

    hora_ini = 9.5
    hora_fin = 16.0
    stop_atr = target_atr

    capitulation = (
        (ind["bar_ret"] < ind["drop_threshold"])
        & (ind["vol_ratio"] > vol_mult)
        & (ind["close_pos"] < (1.0 / 3.0))
        & (close > ind["sma_tend"])
        & (ind["hour"] >= hora_ini)
        & (ind["hour"] <= hora_fin)
        & ind["bar_ret"].notna()
        & ind["drop_threshold"].notna()
        & ind["vol_ratio"].notna()
        & ind["close_pos"].notna()
        & ind["sma_tend"].notna()
        & ind["atr"].notna()
    )

    entries = capitulation.shift(1, fill_value=False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    open_arr = open_.to_numpy()
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = ind["atr"].to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            target_price = entry_price + target_atr * entry_atr
            stop_price = entry_price - stop_atr * entry_atr

            hit_target = close_arr[i] >= target_price
            hit_stop = low_arr[i] <= stop_price
            hit_time = bars_in_trade >= max_bars

            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_price = open_arr[i]
            entry_atr = atr_arr[i] if not np.isnan(atr_arr[i]) else 0.0
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits