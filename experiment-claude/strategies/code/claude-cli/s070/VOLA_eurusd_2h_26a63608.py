import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_n": (5, 30, "int"),
    "pct_lo": (0.05, 0.40, "float"),
    "lookback": (50, 250, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, vol_n, pct_lo, lookback, hold_max):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    realized_vol = log_ret.rolling(window=vol_n).std()

    vol_pct_rank = realized_vol.rolling(window=lookback).apply(
        lambda x: (x[-1] > x[:-1]).mean() if len(x) > 1 else np.nan,
        raw=True,
    )

    vol_median = realized_vol.rolling(window=lookback).median()

    ma_struct = close.rolling(window=vol_n * 2).mean()

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_pct_rank"] = vol_pct_rank
    out["vol_median"] = vol_median
    out["ma_struct"] = ma_struct
    out["close"] = close
    return out


def generate_signals(df, vol_n, pct_lo, lookback, hold_max):
    ind = indicators(df, vol_n, pct_lo, lookback, hold_max)

    realized_vol = ind["realized_vol"]
    vol_pct_rank = ind["vol_pct_rank"]
    vol_median = ind["vol_median"]
    ma_struct = ind["ma_struct"]
    close = ind["close"]

    structure_up = close > ma_struct

    entries = (vol_pct_rank <= pct_lo) & structure_up
    entries = entries.fillna(False)

    vol_expanded = realized_vol > vol_median
    structure_broken = close < ma_struct

    exit_signal = (vol_expanded | structure_broken).fillna(False)

    entries_arr = entries.to_numpy()
    exit_arr = exit_signal.to_numpy()
    n = len(df)

    final_entries = np.zeros(n, dtype=bool)
    final_exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                final_entries[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exit_arr[i] or bars_in_trade >= hold_max:
                final_exits[i] = True
                in_position = False
                bars_in_trade = 0

    entries_out = pd.Series(final_entries, index=df.index)
    exits_out = pd.Series(final_exits, index=df.index)

    return entries_out, exits_out