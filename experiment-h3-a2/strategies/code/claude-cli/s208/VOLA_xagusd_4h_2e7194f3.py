import numpy as np
import pandas as pd

PARAM_SPACE = {
    "umbral_rango": (1.2, 3.5, "float"),
    "n_atr": (5, 30, "int"),
    "n_largo": (50, 300, "int"),
    "umbral_tics": (0.8, 3.0, "float"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, umbral_rango, n_atr, n_largo, umbral_tics, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    range_bar = high - low
    range_ratio = range_bar / atr

    ma_largo = close.rolling(window=n_largo, min_periods=n_largo).mean()

    vol_ma = volume.rolling(window=n_atr, min_periods=n_atr).mean()
    vol_ratio = volume / vol_ma

    ret = close.pct_change()

    out = pd.DataFrame(
        {
            "ret": ret,
            "atr": atr,
            "range_ratio": range_ratio,
            "ma_largo": ma_largo,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_rango, n_atr, n_largo, umbral_tics, hold_bars):
    ind = indicators(df, umbral_rango, n_atr, n_largo, umbral_tics, hold_bars)

    close = df["close"]
    high = df["high"]

    raw_entry = (
        (ind["ret"] < 0)
        & (ind["range_ratio"] > umbral_rango)
        & (close > ind["ma_largo"])
        & (ind["vol_ratio"] > umbral_tics)
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    raw_entry_vals = raw_entry.values
    close_vals = close.values
    high_vals = high.values

    in_position = False
    bars_in_trade = 0
    entry_high = -np.inf

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if close_vals[i] > entry_high or bars_in_trade >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                entry_high = -np.inf
            continue

        if raw_entry_vals[i]:
            entries.iloc[i] = True
            in_position = True
            bars_in_trade = 0
            entry_high = high_vals[i]

    return entries, exits