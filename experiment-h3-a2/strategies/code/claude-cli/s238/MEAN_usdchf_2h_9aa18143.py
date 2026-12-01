import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (10, 60, "int"),
    "k_sd": (1.0, 3.5, "float"),
    "vol_lookback": (50, 300, "int"),
    "pct_vol_bajo": (0.05, 0.5, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, lookback, k_sd, vol_lookback, pct_vol_bajo, hold_max):
    close = df["close"]
    volume = df["volume"]

    sma = close.rolling(window=lookback, min_periods=lookback).mean()
    sd = close.rolling(window=lookback, min_periods=lookback).std()
    lower_band = sma - k_sd * sd

    vol_threshold = volume.rolling(
        window=vol_lookback, min_periods=vol_lookback
    ).quantile(pct_vol_bajo)

    zscore = (close - sma) / sd.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "sma": sma,
            "sd": sd,
            "lower_band": lower_band,
            "vol_threshold": vol_threshold,
            "volume": volume,
            "zscore": zscore,
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback, k_sd, vol_lookback, pct_vol_bajo, hold_max):
    ind = indicators(df, lookback, k_sd, vol_lookback, pct_vol_bajo, hold_max)
    close = df["close"]

    raw_entry = (close <= ind["lower_band"]) & (ind["volume"] < ind["vol_threshold"])
    raw_entry = raw_entry.fillna(False)

    sma = ind["sma"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_bar = -1

    close_vals = close.values
    sma_vals = sma.values
    raw_entry_vals = raw_entry.values

    for i in range(len(df)):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_bar = i
        else:
            bars_held = i - entry_bar
            mean_reverted = (
                not np.isnan(sma_vals[i]) and close_vals[i] >= sma_vals[i]
            )
            time_stop = bars_held >= hold_max
            if mean_reverted or time_stop:
                exits.iloc[i] = True
                in_position = False

    return entries, exits