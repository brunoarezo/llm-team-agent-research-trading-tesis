import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 30, "int"),
    "k": (1.0, 3.0, "float"),
    "abs_ratio": (0.4, 0.8, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, n, k, abs_ratio, vol_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ma = close.rolling(n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n).mean()

    lower_band = ma - k * atr

    rng = (high - low).replace(0, np.nan)
    abs_level = low + abs_ratio * rng
    absorption = (close - low) / rng

    vol_ma = volume.rolling(n).mean()
    vol_ratio = volume / vol_ma

    out = pd.DataFrame(
        {
            "ma": ma,
            "atr": atr,
            "lower_band": lower_band,
            "absorption_ratio": absorption,
            "abs_level": abs_level,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, k, abs_ratio, vol_mult, hold_max):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, n, k, abs_ratio, vol_mult, hold_max)

    pierced_low = low < ind["lower_band"]
    recovered_close = close > ind["lower_band"]
    absorption_ok = close > ind["abs_level"]
    volume_ok = ind["vol_ratio"] > vol_mult

    valid = ind["ma"].notna() & ind["atr"].notna() & ind["vol_ratio"].notna()

    entries = (
        pierced_low
        & recovered_close
        & absorption_ok
        & volume_ok
        & valid
    ).fillna(False)

    exit_by_ma = (close > ind["ma"]).fillna(False)

    n_bars = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    for i in range(n_bars):
        if in_position:
            bars_in_trade += 1
            if exit_by_ma.iloc[i] or bars_in_trade >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
        if not in_position and entries.iloc[i]:
            in_position = True
            bars_in_trade = 0

    return entries, exits