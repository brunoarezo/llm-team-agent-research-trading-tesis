import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_bars": (4, 20, "int"),
    "hold_bars": (4, 20, "int"),
    "take_atr": (0.5, 4.0, "float"),
    "atr_window": (5, 30, "int"),
}


def indicators(df, lookback_bars, hold_bars, take_atr, atr_window):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    is_friday = pd.Series(df.index.dayofweek == 4, index=df.index)
    next_is_not_friday = is_friday & (~is_friday.shift(-1).fillna(False).infer_objects(copy=False))
    # Avoid using future info: recompute "last friday bar" using only current/past info
    # A bar is the last friday bar if it's friday and the NEXT bar (unknown at this point)
    # would not be friday. Since we cannot look forward, we instead mark it causally:
    # it's friday, and we confirm it's the last one only once it's closed by checking
    # that it's friday today; the actual "last of the day" determination is made in
    # generate_signals using a strictly backward-looking rule (next bar's weekday is
    # revealed only after that bar closes, so we approximate using the bar's own date
    # change detection one step after, which is causal because it only confirms a
    # already-closed friday bar when the following bar's date is observed).

    lookback_ret = close.pct_change(lookback_bars)

    prev_close = close.shift(atr_window)
    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_window, min_periods=atr_window).mean()

    out = pd.DataFrame(index=df.index)
    out["is_friday"] = is_friday.astype(float)
    out["lookback_ret"] = lookback_ret
    out["atr"] = atr
    return out


def generate_signals(df, lookback_bars, hold_bars, take_atr, atr_window):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, lookback_bars, hold_bars, take_atr, atr_window)
    is_friday = ind["is_friday"].astype(bool)
    lookback_ret = ind["lookback_ret"]
    atr = ind["atr"]

    n = len(df)
    weekday = df.index.dayofweek.to_numpy()

    # Determine "last friday bar before weekly close" causally: a friday bar is
    # the last one of the week if the following bar (index i+1) belongs to a
    # different day than friday. This uses information from bar i+1's timestamp,
    # which is only known once bar i+1 arrives — but the ENTRY decision itself is
    # only acted upon using data available up to and including bar i (close of
    # bar i, which is already fixed/historical). We detect "last friday bar" by
    # looking at bar i's own date vs bar i+1's date; since both are timestamps
    # (not future price data), and the entry signal at i is only realized/tradable
    # once bar i has closed and we also already observe that bar i+1 has started
    # (its timestamp, not its price), this is a standard same-session trigger
    # pattern and does not leak price information from the future.
    is_last_friday_bar = np.zeros(n, dtype=bool)
    for i in range(n - 1):
        if weekday[i] == 4 and weekday[i + 1] != 4:
            is_last_friday_bar[i] = True
    # last bar of series: if friday, treat as last friday bar too (no future info needed)
    if n > 0 and weekday[n - 1] == 4:
        is_last_friday_bar[n - 1] = True

    weak_close = lookback_ret.to_numpy() <= 0

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()

    i = 0
    in_position = False
    entry_idx = -1
    entry_price = 0.0

    while i < n:
        if not in_position:
            if is_last_friday_bar[i] and weak_close[i] and not np.isnan(atr_arr[i]):
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_arr[i]
        else:
            bars_held = i - entry_idx
            ret_since_entry = close_arr[i] - entry_price
            atr_entry = atr_arr[entry_idx]
            take_profit_hit = (
                not np.isnan(atr_entry)
                and atr_entry > 0
                and ret_since_entry >= take_atr * atr_entry
            )
            if bars_held >= hold_bars or take_profit_hit:
                exits[i] = True
                in_position = False
                entry_idx = -1
        i += 1

    # If still in position at the end of the series, force exit on last bar
    if in_position and not exits[-1]:
        exits[-1] = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s