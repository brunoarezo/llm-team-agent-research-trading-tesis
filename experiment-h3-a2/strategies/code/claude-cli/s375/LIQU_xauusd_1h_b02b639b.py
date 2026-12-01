import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (1, 5, "int"),
    "n_atr": (8, 30, "int"),
    "n_med": (30, 120, "int"),
    "hold_bars": (3, 10, "int"),
    "k_stop": (0.5, 3.0, "float"),
}


def indicators(df, hora_entrada, n_atr, n_med, hold_bars, k_stop):
    high = df["high"]
    low = df["low"]
    close = df["close"]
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
    atr_median = atr.rolling(window=n_med, min_periods=n_med).median()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["hour_utc"] = df.index.hour
    out["quiet_session"] = (atr < atr_median).astype(float)

    return out


def generate_signals(df, hora_entrada, n_atr, n_med, hold_bars, k_stop):
    ind = indicators(df, hora_entrada, n_atr, n_med, hold_bars, k_stop)

    hour_match = ind["hour_utc"] == hora_entrada
    quiet = ind["atr"] < ind["atr_median"]
    valid_data = ind["atr"].notna() & ind["atr_median"].notna()

    entries = (hour_match & quiet & valid_data).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.values)[0]
    low_vals = df["low"].values
    close_vals = df["close"].values
    atr_vals = ind["atr"].values

    for i in entry_idx:
        stop_level = low_vals[i] - k_stop * atr_vals[i]
        target_exit = min(i + hold_bars, n - 1)

        exit_pos = target_exit
        for j in range(i + 1, target_exit + 1):
            if close_vals[j] < stop_level:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True

    return entries, exits