import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "atr_n": (7, 28, "int"),
    "k": (0.5, 4.0, "float"),
    "hold_max": (5, 40, "int"),
    "range_tol": (0.0, 0.3, "float"),
}


def indicators(df, ma_n, atr_n, k, hold_max, range_tol):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    rng = high - low

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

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

    bearish = close < open_

    rng_prev1 = rng.shift(1)
    rng_prev2 = rng.shift(2)

    decreasing_seq = (rng < rng_prev1 * (1.0 - range_tol)) & (
        rng_prev1 < rng_prev2 * (1.0 - range_tol)
    )

    three_bearish = bearish & bearish.shift(1).fillna(False) & bearish.shift(2).fillna(False)

    pattern = three_bearish & decreasing_seq & (close < ma)

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["ma"] = ma
    out["atr"] = atr
    out["bearish"] = bearish
    out["decreasing_seq"] = decreasing_seq
    out["three_bearish"] = three_bearish
    out["pattern"] = pattern
    return out


def generate_signals(df, ma_n, atr_n, k, hold_max, range_tol):
    ind = indicators(df, ma_n, atr_n, k, hold_max, range_tol)
    close = df["close"]
    n = len(df)

    entries = ind["pattern"].fillna(False).to_numpy()
    atr = ind["atr"].to_numpy()
    close_vals = close.to_numpy()

    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    entries_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries[i] and not np.isnan(atr[i]) and not np.isnan(close_vals[i]):
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr[i]
                bars_in_trade = 0
                entries_out[i] = True
                continue
        else:
            bars_in_trade += 1
            target = entry_price + k * entry_atr
            if close_vals[i] > target or bars_in_trade >= hold_max:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0

    entries_series = pd.Series(entries_out, index=df.index)
    exits_series = pd.Series(exits, index=df.index)
    return entries_series, exits_series