import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_caida": (3, 15, "int"),
    "n_atr": (10, 40, "int"),
    "umbral_caida": (1.0, 4.0, "float"),
    "mult_vol": (0.6, 1.6, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_caida, n_atr, umbral_caida, mult_vol, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(n_atr, min_periods=n_atr).mean()
    range_decline = tr.rolling(n_caida, min_periods=n_caida).mean()
    close_sma = close.rolling(n_atr, min_periods=n_atr).mean()
    vol_sma = volume.rolling(n_atr, min_periods=n_atr).mean()

    close_shift = close.shift(n_caida)
    decline_magnitude = close_shift - close
    decline_threshold = umbral_caida * atr
    low_min_n_caida = low.rolling(n_caida, min_periods=n_caida).min()

    return pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "range_decline": range_decline,
            "close_sma": close_sma,
            "vol_sma": vol_sma,
            "decline_magnitude": decline_magnitude,
            "decline_threshold": decline_threshold,
            "low_min_n_caida": low_min_n_caida,
            "volume_actual": volume,
        },
        index=df.index,
    )


def generate_signals(df, n_caida, n_atr, umbral_caida, mult_vol, hold_max):
    ind = indicators(df, n_caida, n_atr, umbral_caida, mult_vol, hold_max)
    close = df["close"]

    cond_a = ind["decline_magnitude"] > ind["decline_threshold"]
    cond_b = ind["range_decline"] < ind["atr"]
    cond_c = ind["volume_actual"] <= (mult_vol * ind["vol_sma"])

    entries = (cond_a & cond_b & cond_c).fillna(False)

    n = len(df)
    idx_arr = np.arange(n)
    entry_idx_series = pd.Series(
        np.where(entries.values, idx_arr, np.nan), index=df.index
    ).ffill()
    bars_since_entry = idx_arr - entry_idx_series.values

    anchor_stop = ind["low_min_n_caida"].where(entries).ffill()

    exit_time = bars_since_entry >= hold_max
    exit_reversion = (close.values > ind["close_sma"].values)
    exit_stop = (close.values < anchor_stop.values)

    exits_raw = exit_time | np.nan_to_num(exit_reversion, nan=0.0).astype(bool) | np.nan_to_num(exit_stop, nan=0.0).astype(bool)

    exits = pd.Series(exits_raw, index=df.index).fillna(False)
    exits = exits & entry_idx_series.notna()

    return entries, exits