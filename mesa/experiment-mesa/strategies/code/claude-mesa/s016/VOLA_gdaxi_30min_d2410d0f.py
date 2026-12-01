import pandas as pd
import numpy as np

PARAM_SPACE = {
    "kmax": (1.0, 2.5, "float"),
    "qtop": (0.5, 0.9, "float"),
    "n_atr": (10, 60, "int"),
    "hold": (2, 12, "int"),
}


def _broker_hour(idx):
    return idx.hour + idx.minute / 60.0


def indicators(df, kmax, qtop, n_atr, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = high - low
    atr = tr.rolling(window=int(n_atr), min_periods=int(n_atr)).mean().shift(1)

    rng = (high - low).replace(0, np.nan)
    pos = (close - low) / rng

    hour = pd.Series(_broker_hour(df.index), index=df.index)
    date = pd.Series(df.index.date, index=df.index)

    in_window = (hour >= 11.0) & (hour <= 16.5)
    not_midnight = ~((df.index.hour == 0) & (df.index.minute == 0))

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["pos"] = pos
    out["hour"] = hour
    out["date_code"] = pd.factorize(date)[0]
    out["in_window"] = in_window.astype(float)
    out["not_midnight"] = not_midnight.astype(float)
    out["ratio_tr_atr"] = tr / atr
    return out


def generate_signals(df, kmax, qtop, n_atr, hold):
    ind = indicators(df, kmax, qtop, n_atr, hold)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    tr = ind["tr"].to_numpy()
    atr = ind["atr"].to_numpy()
    pos = ind["pos"].to_numpy()
    hour = ind["hour"].to_numpy()
    date_code = ind["date_code"].to_numpy()
    in_window = ind["in_window"].to_numpy().astype(bool)
    not_midnight = ind["not_midnight"].to_numpy().astype(bool)

    valid_signal = (
        np.isfinite(atr)
        & (atr > 0)
        & np.isfinite(pos)
        & in_window
        & not_midnight
        & (tr >= kmax * atr)
        & (pos >= qtop)
    )

    hold = int(hold)

    in_position = False
    entry_pos = -1
    exit_anchor_pos = -1  # index of last bar of day with hour < 17.5

    # Precompute, for each bar index, the position of the last in-day bar
    # with hour < 17.5 and belonging to the same date (close-of-day anchor).
    # We only need this looked up at entry time (for bars from entry's date
    # onward), computed causally is fine since it's a fixed schedule based
    # on time-of-day, not future price data.
    last_valid_close_pos = np.full(n, -1, dtype=int)
    current_date = None
    current_last = -1
    for i in range(n):
        d = date_code[i]
        if d != current_date:
            current_date = d
            current_last = -1
        if hour[i] < 17.5 and not_midnight[i]:
            current_last = i
        last_valid_close_pos[i] = current_last

    # Need forward-looking last-bar-of-day-with-hour<17.5 known at exit check
    # time; but since schedule is deterministic by time-of-day (not price),
    # we can precompute per date the max index where hour<17.5, using a
    # backward pass over the whole index (this is schedule metadata, not
    # price/future information).
    day_last_close_idx = {}
    for i in range(n):
        d = date_code[i]
        if hour[i] < 17.5 and not_midnight[i]:
            day_last_close_idx[d] = i

    i = 0
    while i < n - 1:
        if not in_position:
            if valid_signal[i]:
                entry_idx = i + 1
                if entry_idx < n and date_code[entry_idx] == date_code[i]:
                    entries.iloc[entry_idx] = True
                    in_position = True
                    entry_pos = entry_idx
                    d = date_code[entry_idx]
                    exit_anchor_pos = day_last_close_idx.get(d, -1)
                i += 1
                continue
            i += 1
        else:
            target_exit = entry_pos + hold
            if exit_anchor_pos >= entry_pos:
                exit_idx = min(target_exit, exit_anchor_pos)
            else:
                exit_idx = target_exit
            exit_idx = min(exit_idx, n - 1)
            if exit_idx <= entry_pos:
                exit_idx = min(entry_pos + 1, n - 1)
            exits.iloc[exit_idx] = True
            in_position = False
            i = exit_idx + 1

    return entries, exits