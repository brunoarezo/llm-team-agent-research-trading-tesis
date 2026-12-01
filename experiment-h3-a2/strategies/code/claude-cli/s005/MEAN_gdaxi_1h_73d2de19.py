import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (10, 40, "int"),
    "k_entry": (0.5, 2.5, "float"),
    "hold_bars": (2, 10, "int"),
    "pos_in_range": (0.3, 0.7, "float"),
}


def indicators(df, vol_window, k_entry, hold_bars, pos_in_range):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    day = pd.Series(df.index.normalize(), index=df.index)
    is_open_bar = day.ne(day.shift(1))

    prev_close = close.shift(1)
    g = np.log(open_ / prev_close)

    # Serie con solo los gaps de apertura de sesion, en su propio orden temporal,
    # para que la ventana de "20 valores" sean 20 dias, no 20 barras horarias.
    g_open_vals = g[is_open_bar]
    sigma_open_vals = g_open_vals.rolling(window=vol_window, min_periods=vol_window).std()
    # reindex con ffill: en cada barra usa el ultimo sigma conocido hasta esa barra (causal).
    sigma = sigma_open_vals.reindex(df.index, method="ffill")

    z = g / sigma

    rng = high - low
    rel_pos = (close - low) / rng.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["g"] = g
    out["sigma"] = sigma
    out["z"] = z
    out["rel_pos"] = rel_pos
    out["is_open_bar"] = is_open_bar.astype(int)
    return out


def generate_signals(df, vol_window, k_entry, hold_bars, pos_in_range):
    ind = indicators(df, vol_window, k_entry, hold_bars, pos_in_range)

    is_open_bar = ind["is_open_bar"].astype(bool)
    z = ind["z"]
    rel_pos = ind["rel_pos"]

    raw_entry = (
        is_open_bar
        & z.notna()
        & rel_pos.notna()
        & (z < -k_entry)
        & (rel_pos > pos_in_range)
    ).values

    close_vals = df["close"].values
    low_vals = df["low"].values
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    entry_i = -1
    entry_low = None

    for i in range(n):
        if in_pos:
            bars_held = i - entry_i
            if close_vals[i] < entry_low or bars_held >= hold_bars:
                exits.iloc[i] = True
                in_pos = False
        elif raw_entry[i]:
            entries.iloc[i] = True
            in_pos = True
            entry_i = i
            entry_low = low_vals[i]

    return entries, exits