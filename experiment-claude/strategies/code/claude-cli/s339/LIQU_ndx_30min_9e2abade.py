import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (8, 30, "int"),
    "v": (1.1, 2.2, "float"),
    "m": (50, 200, "int"),
    "h": (2, 10, "int"),
}


def indicators(df, n, v, m, h):
    prev_low_min = df["low"].shift(1).rolling(window=n, min_periods=n).min()
    vol_mean = df["volume"].shift(1).rolling(window=n, min_periods=n).mean()
    vol_ratio = df["volume"] / vol_mean
    trend_ma = df["close"].rolling(window=m, min_periods=m).mean()

    swept = df["low"] < prev_low_min
    recovered = df["close"] > prev_low_min
    vol_ok = vol_ratio > v
    trend_ok = df["close"] > trend_ma

    signal_bar = swept & recovered & vol_ok & trend_ok

    out = pd.DataFrame(index=df.index)
    out["prev_low_min"] = prev_low_min
    out["vol_mean"] = vol_mean
    out["vol_ratio"] = vol_ratio
    out["trend_ma"] = trend_ma
    out["swept"] = swept
    out["recovered"] = recovered
    out["vol_ok"] = vol_ok
    out["trend_ok"] = trend_ok
    out["signal_bar"] = signal_bar
    return out


def generate_signals(df, n, v, m, h):
    ind = indicators(df, n, v, m, h)
    signal_bar = ind["signal_bar"]

    entries = signal_bar.shift(1).fillna(False).astype(bool)

    n_bars = len(df)
    exits = pd.Series(False, index=df.index)

    signal_high = df["high"].where(signal_bar)
    signal_low = df["low"].where(signal_bar)

    pending_entry_idx = np.where(entries.values)[0]

    for entry_pos in pending_entry_idx:
        signal_pos = entry_pos - 1
        if signal_pos < 0:
            continue
        sig_high = df["high"].iloc[signal_pos]
        sig_low = df["low"].iloc[signal_pos]

        exit_pos = None
        time_limit = min(entry_pos + h, n_bars - 1)
        for pos in range(entry_pos, min(entry_pos + h, n_bars)):
            close_p = df["close"].iloc[pos]
            if close_p > sig_high or close_p < sig_low:
                exit_pos = pos
                break
        if exit_pos is None:
            exit_pos = time_limit

        exits.iloc[exit_pos] = True

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits