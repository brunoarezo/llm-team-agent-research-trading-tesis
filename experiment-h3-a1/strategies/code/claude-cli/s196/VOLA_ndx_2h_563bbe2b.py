import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 40, "int"),
    "k_sig": (0.5, 2.5, "float"),
    "c_vol": (0.4, 1.2, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, n_vol, k_sig, c_vol, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()
    vol_std = ret.rolling(n_vol).std()
    vol_avg = volume.rolling(n_vol).mean()
    rng = high - low

    bar1_bear = ret.shift(1) < 0
    bar2_bear = ret < 0
    two_bear = bar1_bear & bar2_bear

    cum_ret_2 = (close / close.shift(2)) - 1.0
    thresh = -k_sig * vol_std

    expansion = two_bear & (cum_ret_2 <= thresh)

    vol_contract = volume < (c_vol * vol_avg)
    rng_contract = rng < rng.shift(1)
    contraction = vol_contract & rng_contract

    signal_raw = expansion & contraction

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol_std"] = vol_std
    out["vol_avg"] = vol_avg
    out["cum_ret_2"] = cum_ret_2
    out["thresh"] = thresh
    out["rng"] = rng
    out["expansion"] = expansion.astype(float)
    out["contraction"] = contraction.astype(float)
    out["signal_raw"] = signal_raw.astype(float)
    out["target_level"] = high.shift(1)
    out["invalid_level"] = low
    return out


def generate_signals(df, n_vol, k_sig, c_vol, hold_bars):
    ind = indicators(df, n_vol, k_sig, c_vol, hold_bars)
    close = df["close"]
    n = len(df)

    signal_raw = ind["signal_raw"].fillna(0).astype(bool).to_numpy()
    target_level = ind["target_level"].to_numpy()
    invalid_level = ind["invalid_level"].to_numpy()
    close_arr = close.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    entry_target = np.nan
    entry_invalid = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            hit_target = close_arr[i] > entry_target
            hit_invalid = close_arr[i] < entry_invalid
            time_up = bars_in_trade >= hold_bars
            if hit_target or hit_invalid or time_up:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
                entry_target = np.nan
                entry_invalid = np.nan
            continue

        if i > 0 and signal_raw[i - 1]:
            entries[i] = True
            in_position = True
            bars_in_trade = 0
            entry_target = target_level[i - 1]
            entry_invalid = invalid_level[i - 1]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s