import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ret": (2, 6, "int"),
    "k_std": (1.2, 3.5, "float"),
    "m_vol": (1.2, 3.0, "float"),
    "sma_len": (10, 40, "int"),
    "hold_max": (4, 24, "int"),
}


def indicators(df, n_ret, k_std, m_vol, sma_len, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret_1h = close.pct_change()

    cum_ret_n = close.pct_change(n_ret)

    std_ret_100 = ret_1h.rolling(100, min_periods=20).std()

    vol_ma_100 = volume.rolling(100, min_periods=20).mean()
    vol_ratio = volume / vol_ma_100

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    sma = close.rolling(sma_len, min_periods=1).mean()

    threshold = -k_std * std_ret_100

    out = pd.DataFrame(index=df.index)
    out["ret_1h"] = ret_1h
    out["cum_ret_n"] = cum_ret_n
    out["std_ret_100"] = std_ret_100
    out["capitulation_threshold"] = threshold
    out["vol_ratio"] = vol_ratio
    out["close_pos_in_range"] = close_pos_in_range
    out["sma"] = sma
    return out


def generate_signals(df, n_ret, k_std, m_vol, sma_len, hold_max):
    ind = indicators(df, n_ret, k_std, m_vol, sma_len, hold_max)
    close = df["close"]

    cond_crash = ind["cum_ret_n"] < ind["capitulation_threshold"]
    cond_volume = ind["vol_ratio"] > m_vol
    cond_lower_third = ind["close_pos_in_range"] <= (1.0 / 3.0)

    valid = ind["std_ret_100"].notna() & ind["vol_ratio"].notna() & ind["close_pos_in_range"].notna()

    entries = cond_crash & cond_volume & cond_lower_third & valid
    entries = entries.fillna(False)

    exit_sma = close > ind["sma"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    for i in range(n):
        if in_position:
            bars_held += 1
            if bool(exit_sma.iloc[i]) or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        if not in_position and bool(entries.iloc[i]):
            in_position = True
            bars_held = 0

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits