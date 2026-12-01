import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "k_sigma": (0.5, 3.0, "float"),
    "vol_n": (10, 60, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, ma_n, k_sigma, vol_n, vol_mult, hold_max):
    close = df["close"]
    volume = df["volume"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    sd = close.rolling(ma_n, min_periods=ma_n).std()
    lower_band = ma - k_sigma * sd

    vol_median = volume.rolling(vol_n, min_periods=vol_n).median()
    vol_threshold = vol_median * vol_mult

    close_prev1 = close.shift(1)
    close_prev2 = close.shift(2)

    two_down_closes = (close < close_prev1) & (close_prev1 < close_prev2)
    below_band = close < lower_band
    volume_expansion = volume > vol_threshold

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["vol_median"] = vol_median
    out["vol_threshold"] = vol_threshold
    out["two_down_closes"] = two_down_closes.astype(float)
    out["below_band"] = below_band.astype(float)
    out["volume_expansion"] = volume_expansion.astype(float)
    return out


def generate_signals(df, ma_n, k_sigma, vol_n, vol_mult, hold_max):
    close = df["close"]
    volume = df["volume"]
    n = len(df)

    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    sd = close.rolling(ma_n, min_periods=ma_n).std()
    lower_band = ma - k_sigma * sd

    vol_median = volume.rolling(vol_n, min_periods=vol_n).median()
    vol_threshold = vol_median * vol_mult

    close_prev1 = close.shift(1)
    close_prev2 = close.shift(2)

    setup = (
        (close < close_prev1)
        & (close_prev1 < close_prev2)
        & (close < lower_band)
        & (volume > vol_threshold)
    )
    setup = setup.fillna(False)

    # La entrada se ejecuta en la apertura de la barra siguiente a la señal.
    entry_signal = setup.shift(1).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    ma_values = ma.values
    close_values = close.values
    entry_signal_values = entry_signal.values

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if not in_position:
            if entry_signal_values[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            ma_i = ma_values[i]
            reached_ma = (not math.isnan(ma_i)) and (close_values[i] >= ma_i)
            timed_out = bars_in_position >= hold_max
            if reached_ma or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0

    return entries, exits