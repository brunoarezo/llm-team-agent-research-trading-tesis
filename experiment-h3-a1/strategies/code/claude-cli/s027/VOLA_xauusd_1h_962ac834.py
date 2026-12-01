import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ref": (10, 50, "int"),
    "k_rango": (1.1, 3.0, "float"),
    "q_tics": (0.2, 0.9, "float"),
    "hold_bars": (2, 30, "int"),
    "stop_atr": (0.3, 3.0, "float"),
}


def indicators(df, n_ref, k_rango, q_tics, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    median_tr = true_range.rolling(n_ref).median().shift(1)
    median_vol = volume.rolling(n_ref).median().shift(1)

    range_ratio = true_range / median_tr
    vol_ratio = volume / median_vol
    bearish = (close < open_).astype(float)

    out = pd.DataFrame(
        {
            "true_range": true_range,
            "median_tr": median_tr,
            "median_vol": median_vol,
            "range_ratio": range_ratio,
            "vol_ratio": vol_ratio,
            "bearish": bearish,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_ref, k_rango, q_tics, hold_bars, stop_atr):
    ind = indicators(df, n_ref, k_rango, q_tics, hold_bars, stop_atr)

    signal = (
        (ind["true_range"] > k_rango * ind["median_tr"])
        & (df["volume"] < q_tics * ind["median_vol"])
        & (df["close"] < df["open"])
    )
    signal = signal.fillna(False)

    n = len(df)
    signal_arr = signal.to_numpy()
    close_arr = df["close"].to_numpy(dtype=float)
    high_arr = df["high"].to_numpy(dtype=float)
    low_arr = df["low"].to_numpy(dtype=float)
    median_tr_arr = ind["median_tr"].to_numpy(dtype=float)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    mid_level = 0.0
    stop_level = 0.0
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            price_recovered = close_arr[i] >= mid_level
            time_stop = bars_in_trade >= hold_bars
            hard_stop = close_arr[i] < stop_level
            if price_recovered or time_stop or hard_stop:
                exits_arr[i] = True
                in_position = False
        else:
            if signal_arr[i] and i + 1 < n:
                mtr = median_tr_arr[i]
                if math.isnan(mtr):
                    mtr = 0.0
                entries_arr[i + 1] = True
                in_position = True
                mid_level = (high_arr[i] + low_arr[i]) / 2.0
                stop_level = low_arr[i] - stop_atr * mtr
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits