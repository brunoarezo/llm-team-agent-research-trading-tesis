import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k": (0.5, 3.0, "float"),
    "q": (0.1, 0.6, "float"),
    "tp_atr": (0.5, 4.0, "float"),
    "sl_atr": (0.5, 4.0, "float"),
}


def indicators(df, n_atr, k, q, tp_atr, sl_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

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

    bar_range = (high - low).replace(0.0, np.nan)

    drop_atr = (open_ - close) / atr
    close_pos = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["drop_atr"] = drop_atr
    out["close_pos"] = close_pos
    return out


def generate_signals(df, n_atr, k, q, tp_atr, sl_atr):
    ind = indicators(df, n_atr, k, q, tp_atr, sl_atr)

    drop_atr = ind["drop_atr"]
    close_pos = ind["close_pos"]
    atr = ind["atr"]
    close = df["close"]

    valid = drop_atr.notna() & close_pos.notna()

    entry_signal = valid & (drop_atr > k) & (close_pos < q)

    entries = entry_signal.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0
    in_position = False

    close_vals = close.values
    entries_vals = entries.values
    atr_vals = atr.values

    exit_flags = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            c = close_vals[i]
            tp_level = entry_price + tp_atr * entry_atr
            sl_level = entry_price - sl_atr * entry_atr
            if c >= tp_level or c <= sl_level or bars_in_trade >= 20:
                exit_flags[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_price = close_vals[i]
            entry_atr = atr_vals[i]
            bars_in_trade = 0

    exits = pd.Series(exit_flags, index=df.index)

    return entries, exits