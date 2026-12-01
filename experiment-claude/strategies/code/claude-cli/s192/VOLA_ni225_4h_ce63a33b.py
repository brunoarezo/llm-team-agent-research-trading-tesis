import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "mult_tr": (1.2, 3.0, "float"),
    "n_ma": (10, 60, "int"),
    "hold_max": (2, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, n_atr, mult_tr, n_ma, hold_max):
    tr = _true_range(df)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    ma = df["close"].rolling(window=n_ma, min_periods=n_ma).mean()

    bar_return = df["close"] - df["open"]
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos = (df["close"] - df["low"]) / rng  # 0=low, 1=high

    tr_ratio = tr / atr

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["tr_ratio"] = tr_ratio
    out["bar_return"] = bar_return
    out["close_pos"] = close_pos
    out["ma"] = ma
    out["close_below_ma"] = df["close"] < ma
    return out


def generate_signals(df, n_atr, mult_tr, n_ma, hold_max):
    ind = indicators(df, n_atr, mult_tr, n_ma, hold_max)

    expanded_range = ind["tr_ratio"] > mult_tr
    negative_bar = ind["bar_return"] < 0
    close_upper_half = ind["close_pos"] > 0.5
    below_ma = ind["close_below_ma"]

    raw_entry = expanded_range & negative_bar & close_upper_half & below_ma
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_high = np.nan
    bars_in_trade = 0

    idx = df.index
    close = df["close"].values
    high = df["high"].values
    raw_entry_vals = raw_entry.values

    for i in range(len(idx)):
        if in_position:
            bars_in_trade += 1
            if close[i] > entry_high or bars_in_trade >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_high = np.nan
                bars_in_trade = 0
            continue

        if raw_entry_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_high = high[i]
            bars_in_trade = 0

    return entries, exits