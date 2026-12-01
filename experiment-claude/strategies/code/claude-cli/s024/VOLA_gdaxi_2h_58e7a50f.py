import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 40, "int"),
    "pct_vol": (0.70, 0.95, "float"),
    "lookback_pct": (200, 750, "int"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, n_vol, pct_vol, lookback_pct, hold_bars):
    close = df["close"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))
    vol_real = log_ret.rolling(n_vol).std()

    vol_pct_rank = vol_real.rolling(lookback_pct).apply(
        lambda x: (x[:-1] < x[-1]).mean() if len(x) > 1 else np.nan, raw=True
    )
    vol_median = vol_real.rolling(lookback_pct).median()

    no_new_low = (low >= low.shift(1)) & (close > close.shift(1))

    out = pd.DataFrame(index=df.index)
    out["vol_real"] = vol_real
    out["vol_pct_rank"] = vol_pct_rank
    out["vol_median"] = vol_median
    out["no_new_low"] = no_new_low.astype(float)
    return out


def generate_signals(df, n_vol, pct_vol, lookback_pct, hold_bars):
    ind = indicators(df, n_vol, pct_vol, lookback_pct, hold_bars)

    vol_real = ind["vol_real"]
    vol_pct_rank = ind["vol_pct_rank"]
    vol_median = ind["vol_median"]
    no_new_low = ind["no_new_low"] > 0.5

    entries = (vol_pct_rank >= pct_vol) & no_new_low
    entries = entries.fillna(False)

    exit_by_vol = (vol_real < vol_median).fillna(False)

    exits = pd.Series(False, index=df.index)
    bars_in_trade = -1
    in_position = False

    entries_arr = entries.to_numpy()
    exit_by_vol_arr = exit_by_vol.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_in_trade += 1
            if exit_by_vol_arr[i] or bars_in_trade >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = -1
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits