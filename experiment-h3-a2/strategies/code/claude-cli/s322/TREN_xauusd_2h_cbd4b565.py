import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (20, 60, "int"),
    "n_salida": (8, 25, "int"),
    "atr_mult": (1.5, 4.0, "float"),
    "n_atr": (10, 30, "int"),
}


def indicators(df, n_entrada, n_salida, atr_mult, n_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high_entry = close.shift(1).rolling(n_entrada).max()
    donchian_low_exit = close.shift(1).rolling(n_salida).min()

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(n_atr).mean()

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["donchian_high_entry"] = donchian_high_entry
    out["donchian_low_exit"] = donchian_low_exit
    out["atr"] = atr
    return out


def generate_signals(df, n_entrada, n_salida, atr_mult, n_atr):
    ind = indicators(df, n_entrada, n_salida, atr_mult, n_atr)
    close = df["close"]

    entries = close > ind["donchian_high_entry"]
    entries = entries.fillna(False)

    channel_exit = close < ind["donchian_low_exit"]

    in_position = False
    entry_price = np.nan
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    entries_vals = entries.values
    channel_exit_vals = channel_exit.values
    atr_vals = ind["atr"].values

    for i in range(len(df)):
        if in_position:
            atr_stop = False
            if not np.isnan(atr_vals[i]) and not np.isnan(entry_price):
                atr_stop = close_vals[i] < (entry_price - atr_mult * atr_vals[i])

            if channel_exit_vals[i] or atr_stop:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
        else:
            if entries_vals[i]:
                in_position = True
                entry_price = close_vals[i]

    return entries, exits