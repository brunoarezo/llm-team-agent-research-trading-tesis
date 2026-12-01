import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 40, "int"),
    "k_sigma": (1.0, 3.0, "float"),
    "vol_ratio": (0.3, 1.0, "float"),
    "hold_max": (5, 50, "int"),
}


def indicators(df, ma_n, k_sigma, vol_ratio, hold_max):
    close = df["close"]
    volume = df["volume"]

    returns = close.pct_change()
    roll_mean = close.rolling(window=ma_n, min_periods=ma_n).mean()
    roll_std_ret = returns.rolling(window=ma_n, min_periods=ma_n).std()
    lower_band = roll_mean - k_sigma * roll_std_ret * close

    vol_ma_prev = volume.shift(1).rolling(window=ma_n, min_periods=ma_n).mean()
    vol_ratio_value = volume / vol_ma_prev

    out = pd.DataFrame(
        {
            "ma": roll_mean,
            "ret_std": roll_std_ret,
            "lower_band": lower_band,
            "vol_ma_prev": vol_ma_prev,
            "vol_ratio_value": vol_ratio_value,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, k_sigma, vol_ratio, hold_max):
    ind = indicators(df, ma_n, k_sigma, vol_ratio, hold_max)
    close = df["close"]
    ma = ind["ma"]

    entry_condition = (
        (close < ind["lower_band"])
        & (ind["vol_ratio_value"] < vol_ratio)
        & ind["lower_band"].notna()
        & ind["vol_ratio_value"].notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    ec = entry_condition.to_numpy()
    ma_v = ma.to_numpy()
    close_v = close.to_numpy()
    n = len(df)

    in_position = False
    entry_i = -1

    for i in range(n):
        if not in_position:
            if ec[i]:
                entries.iloc[i] = True
                in_position = True
                entry_i = i
        else:
            bars_held = i - entry_i
            ma_cross = (not np.isnan(ma_v[i])) and (close_v[i] > ma_v[i])
            if ma_cross or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False

    return entries, exits