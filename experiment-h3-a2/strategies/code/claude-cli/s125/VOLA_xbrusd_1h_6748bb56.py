import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_n": (5, 30, "int"),
    "comp_pct": (10.0, 40.0, "float"),
    "break_n": (5, 40, "int"),
    "lookback": (100, 1000, "int"),
    "max_hold": (5, 80, "int"),
}


def indicators(df, vol_n, comp_pct, break_n, lookback, max_hold):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_n).std()

    vol_percentile = realized_vol.rolling(lookback, min_periods=vol_n * 2).apply(
        lambda w: (w[-1] > w).sum() / len(w) * 100.0, raw=True
    )

    is_compressed = vol_percentile <= comp_pct

    rolling_high = df["high"].rolling(break_n).max()
    prior_high = rolling_high.shift(1)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_vol"] = realized_vol
    out["vol_percentile"] = vol_percentile
    out["is_compressed"] = is_compressed
    out["prior_high"] = prior_high
    return out


def generate_signals(df, vol_n, comp_pct, break_n, lookback, max_hold):
    close = df["close"]
    ind = indicators(df, vol_n, comp_pct, break_n, lookback, max_hold)

    compressed_prev = ind["is_compressed"].shift(1).fillna(False)
    breakout = close > ind["prior_high"]

    entries = (compressed_prev & breakout).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if close_arr[i] < entry_price:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_trade = 0
            elif bars_in_trade >= max_hold:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_trade = 0
            else:
                if entries_arr[i] and not in_position:
                    pass
        if not in_position and entries_arr[i]:
            in_position = True
            entry_price = close_arr[i]
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits