import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_pre": (3, 12, "int"),
    "n_tend": (10, 60, "int"),
    "hold_bars": (2, 10, "int"),
    "k_stop": (1.0, 4.0, "float"),
    "vent": (5, 30, "int"),
}


def indicators(df, n_pre, n_tend, hold_bars, k_stop, vent):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret_pre = close.pct_change(n_pre)
    sma_tend = close.rolling(n_tend).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(vent).mean()

    close_n_pre_ago = close.shift(n_pre)

    hour_utc = df.index.hour
    is_entry_window = (hour_utc == 1)

    out = pd.DataFrame(index=df.index)
    out["ret_pre"] = ret_pre
    out["sma_tend"] = sma_tend
    out["atr"] = atr
    out["close_n_pre_ago"] = close_n_pre_ago
    out["is_entry_window"] = is_entry_window.astype(float)
    return out


def generate_signals(df, n_pre, n_tend, hold_bars, k_stop, vent):
    close = df["close"]
    ind = indicators(df, n_pre, n_tend, hold_bars, k_stop, vent)

    ret_pre = ind["ret_pre"]
    sma_tend = ind["sma_tend"]
    atr = ind["atr"]
    close_n_pre_ago = ind["close_n_pre_ago"]
    is_entry_window = ind["is_entry_window"].astype(bool)

    flow_filter = ret_pre < 0
    trend_filter = close > sma_tend

    entries = is_entry_window & flow_filter & trend_filter
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_price = np.nan
    stop_price = np.nan
    target_price = np.nan
    bars_in_trade = 0
    in_position = False

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()
    close_n_pre_ago_arr = close_n_pre_ago.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            c = close_arr[i]

            hit_stop = c <= stop_price
            hit_target = (not np.isnan(target_price)) and (c >= target_price)
            hit_time = bars_in_trade >= hold_bars

            if hit_stop or hit_target or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                stop_price = np.nan
                target_price = np.nan
                bars_in_trade = 0

        if (not in_position) and entries_arr[i]:
            a = atr_arr[i]
            if not np.isnan(a):
                entry_price = close_arr[i]
                stop_price = entry_price - k_stop * a
                target_price = close_n_pre_ago_arr[i]
                in_position = True
                bars_in_trade = 0
            else:
                entries_arr[i] = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits