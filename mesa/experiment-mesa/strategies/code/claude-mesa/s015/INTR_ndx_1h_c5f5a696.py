import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_down": (2, 5, "int"),
    "hold_max": (1, 6, "int"),
    "n_up_exit": (1, 3, "int"),
}


def _broker_hour(df):
    return df.index.hour


def indicators(df, k_down, hold_max, n_up_exit):
    hour = _broker_hour(df)
    date = df.index.normalize()

    down_bar = (df["close"] < df["close"].shift(1)).astype(float)
    up_bar = (df["close"] > df["close"].shift(1)).astype(float)

    # in_block: bars with broker hour between 17 and 22 inclusive
    in_block = pd.Series(((hour >= 17) & (hour <= 22)).astype(float), index=df.index)

    # Only count the down/up streak over bars that are inside the block;
    # reset the running count when a bar is outside the block.
    down_in_block = down_bar * in_block
    up_in_block = up_bar * in_block

    def running_streak(mask_in, within):
        vals = mask_in.values
        inside = within.values
        out = np.zeros(len(vals))
        count = 0.0
        for i in range(len(vals)):
            if inside[i] == 0:
                count = 0.0
            elif vals[i] == 1:
                count += 1.0
            else:
                count = 0.0
            out[i] = count
        return pd.Series(out, index=mask_in.index)

    down_streak = running_streak(down_in_block, in_block)
    up_streak = running_streak(up_in_block, in_block)

    # Opening price of the 17:00 bar of the same session (date)
    open_17 = df["open"].where(hour == 17)
    open_17_session = open_17.groupby(date).transform(
        lambda s: s.ffill().bfill() if False else s.ffill()
    )
    # Forward-fill within the day only, using only past/ present info
    # (the 17:00 open is known as soon as that bar closes/opens, and all
    # subsequent bars of the same day are >= 17:00 given in_block definition)
    open_17_session = open_17.groupby(date).ffill()

    block_in_loss = (df["close"] < open_17_session).astype(float)

    out = pd.DataFrame(
        {
            "hour": hour,
            "in_block": in_block,
            "down_streak": down_streak,
            "up_streak": up_streak,
            "open_17_session": open_17_session,
            "block_in_loss": block_in_loss,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_down, hold_max, n_up_exit):
    ind = indicators(df, k_down, hold_max, n_up_exit)
    hour = ind["hour"].values
    down_streak = ind["down_streak"].values
    block_in_loss = ind["block_in_loss"].values
    date = df.index.normalize().values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entered_today = {}
    in_position = False
    entry_idx = -1
    entry_close = np.nan
    up_count = 0

    closes = df["close"].values

    for t in range(n - 1):
        today = date[t]

        if in_position:
            bars_held = t - entry_idx
            # check up streak from entry
            if closes[t] > closes[t - 1]:
                up_count += 1
            else:
                up_count = 0

            is_close_hour = hour[t] == 23
            exit_now = (
                is_close_hour
                or up_count >= n_up_exit
                or bars_held >= hold_max
            )
            if exit_now:
                # exit at open of t+1, but if close-hour bar, open of next bar
                # is still within 18-23 range per spec; forced close happens
                # at open of the 23:00 bar itself per spec, so we exit at open of t
                # Correction: spec says close at OPEN of 23:00 bar -> that is bar t itself
                pass

        # Entry condition evaluation at bar t (closed), hour between 17 and 21
        if (not in_position) and (17 <= hour[t] <= 21):
            if today not in entered_today:
                cond_down = down_streak[t] >= k_down
                cond_loss = bool(block_in_loss[t])
                if cond_down and cond_loss:
                    # Enter at open of t+1
                    entries[t + 1] = True
                    entered_today[today] = True
                    in_position = True
                    entry_idx = t + 1
                    entry_close = closes[t + 1] if t + 1 < n else np.nan
                    up_count = 0

    # Second pass to generate exits, now that entries are known,
    # done bar by bar to respect forced close at 23:00 bar's open and
    # the early-exit rules (n_up_exit, hold_max), without look-ahead.
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)
    entered_today = {}
    in_position = False
    entry_idx = -1
    up_count = 0

    for t in range(n):
        today = date[t]

        if in_position:
            bars_held = t - entry_idx
            if t > entry_idx:
                if closes[t - 1] > closes[t - 2] if t - 2 >= 0 else False:
                    pass
            # update up_count using bar t-1 -> t transition only if t > entry_idx
            if t > entry_idx:
                if closes[t] > closes[t - 1]:
                    up_count += 1
                else:
                    up_count = 0

            is_close_hour = (hour[t] == 23)
            forced_by_streak = up_count >= n_up_exit
            forced_by_hold = bars_held >= hold_max

            if is_close_hour or forced_by_streak or forced_by_hold:
                exits[t] = True
                in_position = False
                entry_idx = -1
                up_count = 0
                continue

        if (not in_position) and (17 <= hour[t] <= 21):
            if today not in entered_today:
                if t + 1 < n:
                    cond_down = down_streak[t] >= k_down
                    cond_loss = bool(block_in_loss[t])
                    if cond_down and cond_loss:
                        entries[t + 1] = True
                        entered_today[today] = True
                        in_position = True
                        entry_idx = t + 1
                        up_count = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s