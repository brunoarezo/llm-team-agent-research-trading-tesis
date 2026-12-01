import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_lookback": (2, 8, "int"),
    "drop_atr": (1.0, 3.5, "float"),
    "vol_mult": (1.2, 3.0, "float"),
    "exit_ma": (8, 35, "int"),
    "max_hold": (3, 14, "int"),
}


def indicators(df, drop_lookback, drop_atr, vol_mult, exit_ma, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    log_ret = np.log(close / close.shift(1))
    vol_100 = log_ret.rolling(100, min_periods=20).std()
    vol_scaled = vol_100 * np.sqrt(float(drop_lookback))

    ret_n = close / close.shift(drop_lookback) - 1.0

    vol_avg_50 = volume.rolling(50, min_periods=10).mean()
    vol_ratio = volume / vol_avg_50

    bar_range = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / bar_range

    drop_threshold = -drop_atr * vol_scaled

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["vol_scaled"] = vol_scaled
    out["drop_threshold"] = drop_threshold
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["sma_exit"] = close.rolling(exit_ma, min_periods=exit_ma).mean()
    return out


def generate_signals(df, drop_lookback, drop_atr, vol_mult, exit_ma, max_hold):
    ind = indicators(df, drop_lookback, drop_atr, vol_mult, exit_ma, max_hold)
    close = df["close"]

    cond_drop = ind["ret_n"] < ind["drop_threshold"]
    cond_vol = ind["vol_ratio"] > vol_mult
    cond_close_pos = ind["close_pos"] < 0.33

    signal_bar = (cond_drop & cond_vol & cond_close_pos).fillna(False)

    entries = signal_bar.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    sma_exit = ind["sma_exit"]
    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            reverted = bool(close.iloc[i] > sma_exit.iloc[i]) if not pd.isna(sma_exit.iloc[i]) else False
            if reverted or bars_held >= max_hold:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        if entries.iloc[i] and not in_position:
            in_position = True
            bars_held = 0

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits