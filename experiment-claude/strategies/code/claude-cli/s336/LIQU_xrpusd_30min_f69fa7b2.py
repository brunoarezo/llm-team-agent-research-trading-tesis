import pandas as pd
import numpy as np

PARAM_SPACE = {
    "act_window": (10, 80, "int"),
    "quantile_low": (0.10, 0.45, "float"),
    "band_window": (10, 60, "int"),
    "k_band": (1.0, 3.5, "float"),
    "hold_max": (4, 48, "int"),
}


def indicators(df, act_window, quantile_low, band_window, k_band, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    vol_median = volume.rolling(act_window, min_periods=act_window).median()
    vol_quantile_thresh = vol_median.rolling(
        act_window, min_periods=act_window
    ).quantile(quantile_low)

    band_ma = close.rolling(band_window, min_periods=band_window).mean()
    band_std = close.rolling(band_window, min_periods=band_window).std()
    lower_band = band_ma - k_band * band_std

    range_bar = (high - low).replace(0.0, np.nan)
    intrabar_recovery = (close - low) / range_bar

    out = pd.DataFrame(index=df.index)
    out["vol_median"] = vol_median
    out["vol_quantile_thresh"] = vol_quantile_thresh
    out["band_ma"] = band_ma
    out["lower_band"] = lower_band
    out["intrabar_recovery"] = intrabar_recovery
    return out


def generate_signals(df, act_window, quantile_low, band_window, k_band, hold_max):
    close = df["close"]
    volume = df["volume"]

    ind = indicators(df, act_window, quantile_low, band_window, k_band, hold_max)

    low_activity = volume < ind["vol_quantile_thresh"]
    below_band = close < ind["lower_band"]
    intrabar_reversal = ind["intrabar_recovery"] > 0.33

    entries = (low_activity & below_band & intrabar_reversal).fillna(False)

    recovered_band = close > ind["band_ma"]
    vol_recovered = volume > ind["vol_median"]

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    recovered_arr = recovered_band.fillna(False).to_numpy()
    vol_recovered_arr = vol_recovered.fillna(False).to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if recovered_arr[i] or vol_recovered_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits