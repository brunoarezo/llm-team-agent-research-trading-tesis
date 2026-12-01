import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_sigma": (0.5, 3.0, "float"),
    "exp_tics": (1.2, 3.0, "float"),
    "n_vol": (10, 60, "int"),
    "hold_max": (5, 40, "int"),
    "lookback_std": (50, 200, "int"),
}


def indicators(df, k_sigma, exp_tics, n_vol, hold_max, lookback_std):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    r3 = close / close.shift(3) - 1.0
    std_r3 = r3.rolling(lookback_std, min_periods=lookback_std).std()
    threshold_down = -k_sigma * std_r3

    vol_avg = volume.rolling(n_vol, min_periods=n_vol).mean().shift(1)
    vol_ratio = volume / vol_avg

    rng = (high - low).replace(0, np.nan)
    range_pos = (close - low) / rng

    out = pd.DataFrame(index=df.index)
    out["r3"] = r3
    out["std_r3"] = std_r3
    out["threshold_down"] = threshold_down
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["range_pos"] = range_pos
    return out


def generate_signals(df, k_sigma, exp_tics, n_vol, hold_max, lookback_std):
    ind = indicators(df, k_sigma, exp_tics, n_vol, hold_max, lookback_std)

    raw_entry = (
        (ind["r3"] < ind["threshold_down"])
        & (df["volume"] > exp_tics * ind["vol_avg"])
        & (ind["range_pos"] <= (1.0 / 3.0))
    ).fillna(False)

    high_values = df["high"].values
    close_values = df["close"].values
    raw_values = raw_entry.values
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entry_threshold = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False
            if close_values[i] > entry_threshold:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True
            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                entry_threshold = np.nan
        else:
            if raw_values[i] and i >= hold_max:
                window = high_values[i - hold_max:i]
                if window.size > 0 and not np.all(np.isnan(window)):
                    entry_threshold = np.nanmax(window)
                    entries.iloc[i] = True
                    in_position = True
                    bars_held = 0

    return entries, exits