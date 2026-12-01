import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "drop_mult": (0.5, 3.0, "float"),
    "atr_len": (10, 80, "int"),
    "vol_mult": (1.1, 2.5, "float"),
    "vol_len": (20, 150, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, drop_mult, atr_len, vol_mult, vol_len, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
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
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()

    bar_return = close - prev_close

    vol_median = volume.rolling(window=vol_len, min_periods=vol_len).median()
    vol_ratio = volume / vol_median

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    drop_threshold = -drop_mult * atr

    out = pd.DataFrame(
        {
            "atr": atr,
            "bar_return": bar_return,
            "drop_threshold": drop_threshold,
            "vol_ratio": vol_ratio,
            "close_pos": close_pos,
            "bar_mid": (high + low) / 2.0,
            "bar_low": low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, drop_mult, atr_len, vol_mult, vol_len, hold_bars):
    ind = indicators(df, drop_mult, atr_len, vol_mult, vol_len, hold_bars)

    close = df["close"]
    low = df["low"]
    high = df["high"]

    capitulation = (
        (ind["bar_return"] <= ind["drop_threshold"])
        & (ind["vol_ratio"] > vol_mult)
        & (ind["close_pos"] <= 0.25)
        & ind["atr"].notna()
        & ind["vol_ratio"].notna()
        & ind["close_pos"].notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    cap_idx = np.where(capitulation.to_numpy())[0]

    in_position = False
    entry_bar_idx = -1
    entry_bar_low = np.nan
    entry_bar_atr = np.nan
    target_mid = np.nan
    bars_held = 0

    cap_positions = set(cap_idx.tolist())

    for i in range(n):
        if not in_position:
            # signal happened on bar i-1 -> enter at open of bar i
            if (i - 1) in cap_positions:
                entries.iloc[i] = True
                in_position = True
                entry_bar_idx = i - 1
                entry_bar_low = low.iloc[i - 1]
                entry_bar_atr = ind["atr"].iloc[i - 1]
                target_mid = ind["bar_mid"].iloc[i - 1]
                bars_held = 0
        else:
            bars_held += 1
            c = close.iloc[i]

            stop_hit = (
                not np.isnan(entry_bar_atr)
                and c < (entry_bar_low - entry_bar_atr)
            )
            target_hit = (not np.isnan(target_mid)) and (c >= target_mid)
            time_hit = bars_held >= hold_bars

            if stop_hit or target_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_bar_idx = -1
                entry_bar_low = np.nan
                entry_bar_atr = np.nan
                target_mid = np.nan
                bars_held = 0

    return entries, exits