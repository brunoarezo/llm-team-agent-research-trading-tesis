import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_rango": (10, 60, "int"),
    "pct_rango": (0.05, 0.30, "float"),
    "n_ma": (5, 30, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_rango, pct_rango, n_ma, hold_max):
    close = df["close"]
    volume = df["volume"]

    roll_min = close.rolling(n_rango, min_periods=n_rango).min()
    roll_max = close.rolling(n_rango, min_periods=n_rango).max()
    rango = roll_max - roll_min
    close_rank = (close - roll_min) / rango.replace(0, np.nan)

    vol_roll_max = volume.rolling(n_rango, min_periods=n_rango).max()

    sma = close.rolling(n_ma, min_periods=n_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["close_rank"] = close_rank
    out["vol_roll_max"] = vol_roll_max
    out["sma"] = sma
    return out


def generate_signals(df, n_rango, pct_rango, n_ma, hold_max):
    close = df["close"]
    volume = df["volume"]

    ind = indicators(df, n_rango, pct_rango, n_ma, hold_max)
    close_rank = ind["close_rank"]
    vol_roll_max = ind["vol_roll_max"]
    sma = ind["sma"]

    raw_entry = (
        (close_rank < pct_rango)
        & (volume >= vol_roll_max)
        & (close < close.shift(1))
    ).fillna(False)

    cross_up = ((close > sma) & (close.shift(1) <= sma.shift(1))).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    raw_entry_vals = raw_entry.values
    cross_up_vals = cross_up.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if cross_up_vals[i] or bars_in_trade >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits