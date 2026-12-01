import pandas as pd
import numpy as np

PARAM_SPACE = {
    "band_n": (10, 40, "int"),
    "band_k": (1.0, 3.0, "float"),
    "act_mult": (1.1, 2.5, "float"),
    "hold_bars": (3, 20, "int"),
    "atr_mult": (0.5, 2.5, "float"),
}


def indicators(df, band_n, band_k, act_mult, hold_bars, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    sma = close.rolling(band_n, min_periods=band_n).mean()
    std = close.rolling(band_n, min_periods=band_n).std(ddof=0)
    lower_band = sma - band_k * std

    vol_ma = volume.rolling(band_n, min_periods=band_n).mean()
    activity_ratio = volume / vol_ma

    prev_close = close.shift(1)
    prev_close2 = close.shift(2)

    two_down_closes = (close < prev_close) & (prev_close < prev_close2)
    close_below_band = close < lower_band
    activity_expansion = activity_ratio > act_mult

    prev_close_ = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close_).abs(),
            (low - prev_close_).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(band_n, min_periods=band_n).mean()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["lower_band"] = lower_band
    out["vol_ma"] = vol_ma
    out["activity_ratio"] = activity_ratio
    out["atr"] = atr
    out["two_down_closes"] = two_down_closes.astype(float)
    out["close_below_band"] = close_below_band.astype(float)
    out["activity_expansion"] = activity_expansion.astype(float)

    return out


def generate_signals(df, band_n, band_k, act_mult, hold_bars, atr_mult):
    close = df["close"]
    ind = indicators(df, band_n, band_k, act_mult, hold_bars, atr_mult)

    entry_condition = (
        (ind["two_down_closes"] > 0)
        & (ind["close_below_band"] > 0)
        & (ind["activity_expansion"] > 0)
    )

    entries = entry_condition.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_indices = np.flatnonzero(entries.to_numpy())

    close_arr = close.to_numpy()
    sma_arr = ind["sma"].to_numpy()
    low_arr = df["low"].to_numpy()
    atr_arr = ind["atr"].to_numpy()

    in_position = False
    position_end_idx = -1

    for i in range(n):
        if not in_position:
            if entries.iloc[i]:
                in_position = True
                entry_idx = i
                entry_low = low_arr[i]
                entry_atr = atr_arr[i]
                stop_level = entry_low - atr_mult * entry_atr if not np.isnan(entry_atr) else -np.inf
                position_end_idx = min(i + hold_bars, n - 1)
        else:
            reason_a = (not np.isnan(sma_arr[i])) and (close_arr[i] > sma_arr[i])
            reason_b = i >= position_end_idx
            reason_c = close_arr[i] < stop_level
            if reason_a or reason_b or reason_c:
                exits.iloc[i] = True
                in_position = False

    return entries, exits