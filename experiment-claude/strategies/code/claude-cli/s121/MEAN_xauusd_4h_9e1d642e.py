import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "vol_n": (5, 30, "int"),
    "vol_mult": (1.2, 4.0, "float"),
    "exit_n": (2, 20, "int"),
}


def indicators(df, atr_n, k_atr, vol_n, vol_mult, exit_n):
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
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_return = close - prev_close
    norm_return = bar_return / atr

    vol_avg = volume.rolling(vol_n, min_periods=vol_n).mean()
    vol_ratio = volume / vol_avg

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    exit_ma = close.rolling(exit_n, min_periods=exit_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["norm_return"] = norm_return
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["exit_ma"] = exit_ma
    return out


def generate_signals(df, atr_n, k_atr, vol_n, vol_mult, exit_n):
    ind = indicators(df, atr_n, k_atr, vol_n, vol_mult, exit_n)

    capitulation = (
        (ind["norm_return"] < -k_atr)
        & (ind["vol_ratio"] > vol_mult)
        & (ind["close_pos"] < 0.35)
    )
    capitulation = capitulation.fillna(False)

    entries = capitulation.shift(1).fillna(False)

    exits = (df["close"] > ind["exit_ma"]).fillna(False)

    entries = entries & ~exits

    return entries, exits