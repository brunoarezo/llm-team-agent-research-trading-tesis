import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "atr_n": (5, 30, "int"),
    "chandelier_mult": (1.5, 5.0, "float"),
    "hold_max": (20, 200, "int"),
}


def indicators(df, donchian_n, atr_n, chandelier_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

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

    donchian_high = high.shift(1).rolling(donchian_n, min_periods=donchian_n).max()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["donchian_high"] = donchian_high
    out["tr"] = tr
    return out


def generate_signals(df, donchian_n, atr_n, chandelier_mult, hold_max):
    high = df["high"]
    close = df["close"]

    ind = indicators(df, donchian_n, atr_n, chandelier_mult, hold_max)
    donchian_high = ind["donchian_high"]
    atr = ind["atr"]

    valid = donchian_high.notna() & atr.notna()
    raw_entries = (close > donchian_high) & valid

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    high_vals = high.to_numpy()
    atr_vals = atr.to_numpy()
    entry_signal = raw_entries.to_numpy()

    in_position = False
    running_max_high = -np.inf
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            # Actualiza el máximo rodante con el high de la barra ya cerrada actual
            if high_vals[i] > running_max_high:
                running_max_high = high_vals[i]

            chandelier_stop = running_max_high - chandelier_mult * atr_vals[i]

            hit_trailing_stop = (not np.isnan(chandelier_stop)) and (close_vals[i] < chandelier_stop)
            hit_time_stop = bars_in_trade >= hold_max

            if hit_trailing_stop or hit_time_stop:
                exits[i] = True
                in_position = False
                running_max_high = -np.inf
                bars_in_trade = 0
        else:
            if entry_signal[i]:
                entries[i] = True
                in_position = True
                running_max_high = high_vals[i]
                bars_in_trade = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s