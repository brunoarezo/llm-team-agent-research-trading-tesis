import pandas as pd
import numpy as np

PARAM_SPACE = {
    "s": (3, 10, "int"),
    "f": (0.3, 0.9, "float"),
    "p": (0.5, 3.0, "float"),
    "hold_bars": (5, 60, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    a = df["high"] - df["low"]
    b = (df["high"] - prev_close).abs()
    c = (df["low"] - prev_close).abs()
    return pd.concat([a, b, c], axis=1).max(axis=1)


def indicators(df, s, f, p, hold_bars):
    tr = _true_range(df)
    atr48 = tr.rolling(48, min_periods=48).mean()

    down = (df["close"] < df["close"].shift(1)).astype(int)
    grp = (down != down.shift(1)).cumsum()
    consec_down = down.groupby(grp).cumcount() + 1
    consec_down = consec_down.where(down == 1, 0)

    mean_prev_range = tr.shift(1).rolling(s - 1, min_periods=s - 1).mean()
    cum_return = df["close"] / df["close"].shift(s) - 1
    tr_ratio = tr / mean_prev_range

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr48"] = atr48
    out["consec_down"] = consec_down
    out["mean_prev_range"] = mean_prev_range
    out["tr_ratio"] = tr_ratio
    out["cum_return"] = cum_return
    return out


def generate_signals(df, s, f, p, hold_bars):
    ind = indicators(df, s, f, p, hold_bars)
    n = len(df)

    consec_down = ind["consec_down"].to_numpy()
    tr = ind["true_range"].to_numpy()
    mean_prev_range = ind["mean_prev_range"].to_numpy()
    atr48 = ind["atr48"].to_numpy()
    cum_return = ind["cum_return"].to_numpy()

    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()

    with np.errstate(invalid="ignore"):
        seq_complete = consec_down >= s
        exhaustion = tr < (f * mean_prev_range)
        strong_move = np.abs(cum_return) > (p * atr48)

    valid = (
        ~np.isnan(mean_prev_range) & ~np.isnan(atr48) & ~np.isnan(cum_return)
    )
    raw_entry = seq_complete & exhaustion & strong_move & valid

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1
    entry_low = np.nan
    seq_first_high = np.nan
    below_count = 0

    for i in range(n):
        if in_position:
            bars_held = i - entry_bar
            if bars_held >= 1:
                exit_now = False

                if close[i] > seq_first_high:
                    exit_now = True

                if close[i] < entry_low:
                    below_count += 1
                else:
                    below_count = 0
                if below_count >= 2:
                    exit_now = True

                if bars_held >= hold_bars:
                    exit_now = True

                if exit_now:
                    exits[i] = True
                    in_position = False
                    entry_bar = -1
                    below_count = 0

        if not in_position:
            first_idx = i - s + 1
            if raw_entry[i] and first_idx >= 0:
                entries[i] = True
                in_position = True
                entry_bar = i
                entry_low = low[i]
                seq_first_high = high[first_idx]
                below_count = 0

    entries_s = pd.Series(entries, index=df.index, dtype=bool)
    exits_s = pd.Series(exits, index=df.index, dtype=bool)
    return entries_s, exits_s