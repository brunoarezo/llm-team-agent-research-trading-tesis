import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 40, "int"),
    "band_mult": (0.5, 3.0, "float"),
    "atr_n": (7, 30, "int"),
    "rango_mult": (1.2, 3.5, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, ma_n, band_mult, atr_n, rango_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ma = close.rolling(ma_n).mean()
    std = close.rolling(ma_n).std()
    lower_band = ma - band_mult * std

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    true_range_ratio = tr / atr
    volume_decreasing = volume < volume.shift(1)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["std"] = std
    out["lower_band"] = lower_band
    out["tr"] = tr
    out["atr"] = atr
    out["true_range_ratio"] = true_range_ratio
    out["volume"] = volume
    out["prev_volume"] = volume.shift(1)
    out["volume_decreasing"] = volume_decreasing.astype(float)
    return out


def generate_signals(df, ma_n, band_mult, atr_n, rango_mult, hold_max):
    close = df["close"]

    ind = indicators(df, ma_n, band_mult, atr_n, rango_mult, hold_max)

    # Condiciones evaluadas sobre la barra anterior ya cerrada.
    panic_close = (close.shift(1) < ind["lower_band"].shift(1))
    extended_range = (ind["true_range_ratio"].shift(1) > rango_mult)
    volume_fading = ind["volume_decreasing"].shift(1) > 0

    entries_raw = panic_close & extended_range & volume_fading
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if not in_position:
            if entries_raw.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            recovered_ma = close.iloc[i] >= ind["ma"].iloc[i] if not np.isnan(ind["ma"].iloc[i]) else False
            timed_out = bars_in_position >= hold_max
            if recovered_ma or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0

    return entries, exits