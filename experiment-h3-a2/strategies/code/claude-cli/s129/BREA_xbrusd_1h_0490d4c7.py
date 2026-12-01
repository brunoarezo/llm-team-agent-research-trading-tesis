import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "vol_mult": (1.1, 3.0, "float"),
    "exit_n": (5, 25, "int"),
    "stop_atr": (1.0, 4.0, "float"),
    "max_hold": (10, 100, "int"),
}


def indicators(df, donchian_n, vol_mult, exit_n, stop_atr, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    exit_n_eff = min(exit_n, max(donchian_n - 1, 1))

    donchian_high = high.shift(1).rolling(donchian_n, min_periods=donchian_n).max()
    exit_low = low.shift(1).rolling(exit_n_eff, min_periods=exit_n_eff).min()

    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()
    atr_median200 = atr14.rolling(200, min_periods=50).median()

    vol_shifted = volume.shift(1)
    hour_of_day = pd.Series(df.index.hour, index=df.index)
    tmp = pd.DataFrame({"vol": vol_shifted, "hour": hour_of_day})
    hourly_median = tmp.groupby("hour")["vol"].rolling(20, min_periods=5).median()
    hourly_median = hourly_median.reset_index(level=0, drop=True)
    hourly_median = hourly_median.reindex(df.index)

    vol_ratio = volume / hourly_median.replace(0, np.nan)

    breakout = close > donchian_high
    vol_ok = vol_ratio > vol_mult
    atr_ok = atr14 > atr_median200

    raw_entry = (breakout & vol_ok & atr_ok).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["exit_low"] = exit_low
    out["atr14"] = atr14
    out["atr_median200"] = atr_median200
    out["hourly_vol_median"] = hourly_median
    out["vol_ratio"] = vol_ratio
    out["raw_entry"] = raw_entry
    return out


def generate_signals(df, donchian_n, vol_mult, exit_n, stop_atr, max_hold):
    ind = indicators(df, donchian_n, vol_mult, exit_n, stop_atr, max_hold)

    raw_entry = ind["raw_entry"].to_numpy()
    exit_low = ind["exit_low"].to_numpy()
    atr14 = ind["atr14"].to_numpy()
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()

    n = len(df)
    entries_list = [False] * n
    exits_list = [False] * n

    in_position = False
    entry_price = 0.0
    entry_atr = 0.0
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if bool(raw_entry[i]):
                in_position = True
                entry_price = close[i]
                entry_atr = atr14[i] if not np.isnan(atr14[i]) else 0.0
                entry_idx = i
                entries_list[i] = True
        else:
            exit_channel = (not np.isnan(exit_low[i])) and (close[i] < exit_low[i])
            stop_level = entry_price - stop_atr * entry_atr
            exit_stop = low[i] <= stop_level
            exit_hold = (i - entry_idx) >= max_hold

            if exit_channel or exit_stop or exit_hold:
                exits_list[i] = True
                in_position = False

    entries = pd.Series(entries_list, index=df.index, dtype=bool)
    exits = pd.Series(exits_list, index=df.index, dtype=bool)
    return entries, exits