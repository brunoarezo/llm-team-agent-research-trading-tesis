import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "vol_mult": (1.5, 4.0, "float"),
    "close_pos_th": (0.15, 0.45, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, vol_n, vol_mult, close_pos_th, hold_bars):
    vol_avg = df["volume"].rolling(vol_n, min_periods=vol_n).mean().shift(1)
    vol_ratio = df["volume"] / vol_avg

    rng = df["high"] - df["low"]
    close_pos = (df["close"] - df["low"]) / rng.replace(0, np.nan)

    is_bearish = df["close"] < df["open"]

    out = pd.DataFrame(index=df.index)
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["is_bearish"] = is_bearish.astype(float)
    return out


def generate_signals(df, vol_n, vol_mult, close_pos_th, hold_bars):
    ind = indicators(df, vol_n, vol_mult, close_pos_th, hold_bars)

    capitulation = (
        (ind["vol_ratio"] > vol_mult)
        & (ind["close_pos"] < close_pos_th)
        & (df["close"] < df["open"])
    )
    capitulation = capitulation.fillna(False)

    entries = capitulation.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    high_vals = df["high"].to_numpy()
    close_vals = df["close"].to_numpy()

    for i in entry_idx:
        entry_bar_high = high_vals[i - 1] if i - 1 >= 0 else np.nan
        target_time_exit = min(i + hold_bars, n - 1)

        exit_i = target_time_exit
        for j in range(i + 1, min(i + hold_bars, n - 1) + 1):
            if close_vals[j] > entry_bar_high:
                exit_i = j
                break

        exits.iloc[exit_i] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits