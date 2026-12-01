import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (30, 90, "int"),
    "n_salida": (10, 45, "int"),
    "atr_n": (7, 28, "int"),
    "atr_mult": (2.0, 6.0, "float"),
}


def indicators(df, n_entrada, n_salida, atr_n, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high_entry = high.rolling(n_entrada).max().shift(1)
    donchian_low_exit = low.rolling(n_salida).min().shift(1)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    running_max_since_entry = close.expanding().max()
    trailing_stop_level = running_max_since_entry - atr_mult * atr

    out = pd.DataFrame(index=df.index)
    out["donchian_high_entry"] = donchian_high_entry
    out["donchian_low_exit"] = donchian_low_exit
    out["atr"] = atr
    out["trailing_stop_level"] = trailing_stop_level
    return out


def generate_signals(df, n_entrada, n_salida, atr_n, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high_entry = high.rolling(n_entrada).max().shift(1)
    donchian_low_exit = low.rolling(n_salida).min().shift(1)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    entries = (close > donchian_high_entry) & donchian_high_entry.notna()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    peak_close = np.nan

    close_vals = close.values
    donch_exit_vals = donchian_low_exit.values
    atr_vals = atr.values
    entries_vals = entries.values

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                peak_close = close_vals[i]
        else:
            peak_close = max(peak_close, close_vals[i])

            channel_exit = (
                not np.isnan(donch_exit_vals[i]) and close_vals[i] < donch_exit_vals[i]
            )
            atr_exit = (
                not np.isnan(atr_vals[i])
                and close_vals[i] < peak_close - atr_mult * atr_vals[i]
            )

            if channel_exit or atr_exit:
                exits.iloc[i] = True
                in_position = False
                peak_close = np.nan

    return entries, exits