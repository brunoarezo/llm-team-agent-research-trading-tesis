import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 50, "int"),
    "k_dev": (0.5, 3.0, "float"),
    "act_mult": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_n, k_dev, act_mult, hold_max):
    close = df["close"]
    volume = df["volume"]

    media = close.rolling(ma_n).mean()
    desvest = close.rolling(ma_n).std()
    banda = media - k_dev * desvest

    vol_ma = volume.shift(1).rolling(ma_n).mean()
    actividad_ratio = volume / vol_ma

    out = pd.DataFrame(
        {
            "media": media,
            "desvest": desvest,
            "banda": banda,
            "vol_ma": vol_ma,
            "actividad_ratio": actividad_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, k_dev, act_mult, hold_max):
    ind = indicators(df, ma_n, k_dev, act_mult, hold_max)

    close = df["close"]
    volume = df["volume"]
    media = ind["media"]
    banda = ind["banda"]
    vol_ma = ind["vol_ma"]

    raw_entry = (
        (close < banda)
        & (volume > act_mult * vol_ma)
        & banda.notna()
        & vol_ma.notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    for i in range(len(df)):
        if not in_position:
            if bool(raw_entry.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            reverted = pd.notna(media.iloc[i]) and close.iloc[i] >= media.iloc[i]
            timed_out = bars_since_entry >= hold_max
            if reverted or timed_out:
                exits.iloc[i] = True
                in_position = False

    return entries, exits