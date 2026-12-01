import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 40, "int"),
    "k_band": (1.2, 3.0, "float"),
    "k_wick": (0.1, 0.6, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_n, k_band, k_wick, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    m = close.rolling(ma_n).mean()
    s = close.rolling(ma_n).std()

    lower_band = m - k_band * s
    stop_band = m - 2 * k_band * s

    vol_ma = volume.rolling(ma_n).mean()
    vol_prev = volume.shift(1)

    rng = (high - low).replace(0, np.nan)
    wick_ratio = (close - low) / rng

    below_band = close < lower_band
    decaying_activity = (volume < vol_prev) & (volume < vol_ma)
    absorption = wick_ratio > k_wick

    out = pd.DataFrame(index=df.index)
    out["m"] = m
    out["s"] = s
    out["lower_band"] = lower_band
    out["stop_band"] = stop_band
    out["vol_ma"] = vol_ma
    out["vol_prev"] = vol_prev
    out["wick_ratio"] = wick_ratio
    out["below_band"] = below_band
    out["decaying_activity"] = decaying_activity
    out["absorption"] = absorption

    return out


def generate_signals(df, ma_n, k_band, k_wick, hold_max):
    ind = indicators(df, ma_n, k_band, k_wick, hold_max)
    close = df["close"]

    entry_raw = (
        ind["below_band"]
        & ind["decaying_activity"]
        & ind["absorption"]
        & ind["m"].notna()
        & ind["s"].notna()
        & ind["vol_ma"].notna()
        & ind["wick_ratio"].notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    m_vals = ind["m"].values
    stop_vals = ind["stop_band"].values
    entry_vals = entry_raw.values

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            m_i = m_vals[i]
            stop_i = stop_vals[i]
            price = close_vals[i]

            reverted = (not np.isnan(m_i)) and (price > m_i)
            stopped = (not np.isnan(stop_i)) and (price < stop_i)
            timed_out = bars_in_trade >= hold_max

            if reverted or stopped or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits