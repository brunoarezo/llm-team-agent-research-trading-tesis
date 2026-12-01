import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_sma": (10, 60, "int"),
    "atr_n": (7, 28, "int"),
    "k_atr": (1.0, 3.5, "float"),
    "vol_ratio_max": (0.5, 1.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_sma, atr_n, k_atr, vol_ratio_max, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(window=n_sma, min_periods=n_sma).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    log_ret = np.log(close / close.shift(1))
    vol_short = log_ret.rolling(window=atr_n, min_periods=atr_n).std()
    vol_long = log_ret.rolling(window=4 * atr_n, min_periods=4 * atr_n).std()
    vol_ratio = vol_short / vol_long

    lower_band = sma - k_atr * atr

    out = pd.DataFrame(
        {
            "sma": sma,
            "atr": atr,
            "lower_band": lower_band,
            "vol_short": vol_short,
            "vol_long": vol_long,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_sma, atr_n, k_atr, vol_ratio_max, hold_max):
    ind = indicators(df, n_sma, atr_n, k_atr, vol_ratio_max, hold_max)

    close = df["close"]

    sma_prev = ind["sma"].shift(1)
    lower_band_prev = ind["lower_band"].shift(1)
    vol_ratio_prev = ind["vol_ratio"].shift(1)

    close_prev = close.shift(1)

    oversold = close_prev < lower_band_prev
    low_vol_regime = vol_ratio_prev < vol_ratio_max

    entries_raw = oversold & low_vol_regime
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries_raw.to_numpy()
    close_arr = close.to_numpy()
    sma_prev_arr = sma_prev.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            sma_val = sma_prev_arr[i]
            reverted = (not np.isnan(sma_val)) and (close_arr[i] >= sma_val)
            timed_out = bars_in_trade >= hold_max
            if reverted or timed_out:
                exits_out[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits