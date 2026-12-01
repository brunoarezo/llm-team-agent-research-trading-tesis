import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (5, 30, "int"),
    "vol_mult": (1.0, 2.5, "float"),
    "ma_n": (10, 100, "int"),
    "hold_max": (5, 100, "int"),
}


def indicators(df, vol_n, vol_mult, ma_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(window=vol_n, min_periods=vol_n).std()
    vol_median_100 = realized_vol.rolling(window=100, min_periods=50).median()
    vol_ratio = realized_vol / vol_median_100

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_median_100"] = vol_median_100
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["ma"] = ma
    out["vol_spike"] = vol_ratio > vol_mult
    out["close_pos_mid"] = (close_pos >= 1.0 / 3.0) & (close_pos <= 2.0 / 3.0)
    out["below_ma"] = close < ma
    out["vol_exit"] = vol_ratio < 1.0
    return out


def generate_signals(df, vol_n, vol_mult, ma_n, hold_max):
    ind = indicators(df, vol_n, vol_mult, ma_n, hold_max)

    vol_spike = ind["vol_spike"].fillna(False).to_numpy()
    close_pos_mid = ind["close_pos_mid"].fillna(False).to_numpy()
    below_ma = ind["below_ma"].fillna(False).to_numpy()
    vol_exit = ind["vol_exit"].fillna(False).to_numpy()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    max_hold = int(hold_max)

    for i in range(n):
        if not in_position:
            if vol_spike[i] and close_pos_mid[i] and below_ma[i]:
                entries.iat[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if vol_exit[i] or bars_in_pos >= max_hold:
                exits.iat[i] = True
                in_position = False

    return entries, exits