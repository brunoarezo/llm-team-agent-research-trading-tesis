import pandas as pd
import numpy as np

PARAM_SPACE = {
    "squeeze_n": (5, 30, "int"),
    "squeeze_pct": (10.0, 40.0, "float"),
    "vol_mult": (1.2, 3.0, "float"),
    "exit_n": (5, 30, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, squeeze_n, squeeze_pct, vol_mult, exit_n, hold_max):
    squeeze_n = int(squeeze_n)
    exit_n = int(exit_n)
    hold_max = int(hold_max)

    rng = df["high"] - df["low"]
    rng_mean_short = rng.rolling(squeeze_n).mean()
    rng_mean_long_pct = rng_mean_short.rolling(200, min_periods=squeeze_n).quantile(
        squeeze_pct / 100.0
    )

    is_squeeze = rng_mean_short < rng_mean_long_pct

    prior_high = df["high"].shift(1).rolling(squeeze_n).max()
    breakout = df["close"] > prior_high

    vol_mean_prior = df["volume"].shift(1).rolling(squeeze_n).mean()
    vol_expansion = df["volume"] > (vol_mult * vol_mean_prior)

    exit_low = df["low"].shift(1).rolling(exit_n).min()

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["rng_mean_short"] = rng_mean_short
    out["rng_mean_long_pct"] = rng_mean_long_pct
    out["is_squeeze"] = is_squeeze.astype(float)
    out["prior_high"] = prior_high
    out["breakout"] = breakout.astype(float)
    out["vol_mean_prior"] = vol_mean_prior
    out["vol_expansion"] = vol_expansion.astype(float)
    out["exit_low"] = exit_low

    return out


def generate_signals(df, squeeze_n, squeeze_pct, vol_mult, exit_n, hold_max):
    squeeze_n = int(squeeze_n)
    exit_n = int(exit_n)
    hold_max = int(hold_max)

    ind = indicators(df, squeeze_n, squeeze_pct, vol_mult, exit_n, hold_max)

    entries = (
        (ind["is_squeeze"] == 1.0)
        & (ind["breakout"] == 1.0)
        & (ind["vol_expansion"] == 1.0)
    ).fillna(False)

    exit_channel = (df["close"] < ind["exit_low"]).fillna(False)

    entries_arr = entries.to_numpy()
    exit_channel_arr = exit_channel.to_numpy()
    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if exit_channel_arr[i] or bars_in_position >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_position = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits