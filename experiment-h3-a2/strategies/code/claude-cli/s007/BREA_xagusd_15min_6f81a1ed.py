import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_bars": (5, 40, "int"),
    "vol_len": (10, 60, "int"),
    "vol_mult": (1.2, 4.0, "float"),
    "hold_bars": (2, 20, "int"),
    "body_ratio": (0.4, 0.8, "float"),
}


def indicators(df, range_bars, vol_len, vol_mult, hold_bars, body_ratio):
    prev_high = df["high"].shift(1).rolling(range_bars).max()
    vol_median = df["volume"].shift(1).rolling(vol_len).median()
    volume_ratio = df["volume"] / vol_median

    rng = df["high"] - df["low"]
    close_position = (df["close"] - df["low"]) / rng.replace(0, np.nan)

    body = df["close"] - df["open"]

    out = pd.DataFrame(
        {
            "prev_high": prev_high,
            "vol_median": vol_median,
            "volume_ratio": volume_ratio,
            "close_position": close_position,
            "body": body,
        },
        index=df.index,
    )
    return out


def generate_signals(df, range_bars, vol_len, vol_mult, hold_bars, body_ratio):
    ind = indicators(df, range_bars, vol_len, vol_mult, hold_bars, body_ratio)

    signal_bar = (
        (df["close"] > ind["prev_high"])
        & (df["volume"] > vol_mult * ind["vol_median"])
        & (ind["body"] > 0)
        & (ind["close_position"] > body_ratio)
    ).fillna(False)

    n = len(df)
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    signal_arr = signal_bar.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1
    signal_low = np.nan

    for i in range(1, n):
        if in_position:
            bars_held = i - entry_bar
            if bars_held >= hold_bars or closes[i] < signal_low:
                exits[i] = True
                in_position = False

        if not in_position and not exits[i]:
            if signal_arr[i - 1]:
                entries[i] = True
                in_position = True
                entry_bar = i
                signal_low = lows[i - 1]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits