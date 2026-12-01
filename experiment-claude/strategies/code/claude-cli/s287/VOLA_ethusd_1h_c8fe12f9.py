import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "exp_mult": (1.5, 4.0, "float"),
    "close_pos": (0.3, 0.8, "float"),
    "take_atr": (0.5, 3.0, "float"),
    "hold_max": (4, 48, "int"),
}


def indicators(df, atr_n, exp_mult, close_pos, take_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    tr = high - low
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_prev = atr.shift(1)

    rng = (high - low).replace(0, np.nan)
    close_frac = (close - low) / rng

    is_range_expansion = tr > (exp_mult * atr_prev)
    is_bearish = close < open_
    is_recovered = close_frac > close_pos

    panic_bar = is_range_expansion & is_bearish & is_recovered

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["close_frac"] = close_frac
    out["panic_bar"] = panic_bar.astype(bool)
    return out


def generate_signals(df, atr_n, exp_mult, close_pos, take_atr, hold_max):
    ind = indicators(df, atr_n, exp_mult, close_pos, take_atr, hold_max)
    n = len(df)

    panic_bar = ind["panic_bar"].to_numpy()
    atr = ind["atr"].to_numpy()
    close = df["close"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Entrada en la apertura de la barra siguiente a una barra de pánico.
    raw_entry = np.zeros(n, dtype=bool)
    raw_entry[1:] = panic_bar[:-1]

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    for i in range(n):
        if not in_position:
            if raw_entry[i] and not np.isnan(atr[i - 1]) if i > 0 else False:
                pass

        if in_position:
            bars_held += 1
            target = entry_price + take_atr * entry_atr
            if (not np.isnan(target) and close[i] > target) or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0
        else:
            if raw_entry[i]:
                ref_atr = atr[i - 1] if i > 0 else np.nan
                if not np.isnan(ref_atr):
                    entries[i] = True
                    in_position = True
                    entry_price = close[i]
                    entry_atr = ref_atr
                    bars_held = 0

    entries = pd.Series(entries, index=df.index, dtype=bool)
    exits = pd.Series(exits, index=df.index, dtype=bool)
    return entries, exits