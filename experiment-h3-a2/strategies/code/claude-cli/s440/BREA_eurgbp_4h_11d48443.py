import numpy as np
import pandas as pd

PARAM_SPACE = {
    "channel_len": (15, 70, "int"),
    "width_pct": (0.1, 0.5, "float"),
    "exit_ratio": (0.5, 1.5, "float"),
    "stop_len": (5, 20, "int"),
}


def indicators(df, channel_len, width_pct, exit_ratio, stop_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_high_max = high.shift(1).rolling(channel_len).max()
    prev_low_min = low.shift(1).rolling(channel_len).min()

    width = (prev_high_max - prev_low_min) / close

    width_rank = width.rolling(500).apply(
        lambda s: (s.iloc[:-1] <= s.iloc[-1]).mean() if len(s) > 1 else np.nan,
        raw=False,
    )

    stop_low_min = low.shift(1).rolling(stop_len).min()

    out = pd.DataFrame(index=df.index)
    out["prev_high_max"] = prev_high_max
    out["prev_low_min"] = prev_low_min
    out["width"] = width
    out["width_rank"] = width_rank
    out["stop_low_min"] = stop_low_min
    return out


def generate_signals(df, channel_len, width_pct, exit_ratio, stop_len):
    ind = indicators(df, channel_len, width_pct, exit_ratio, stop_len)

    close = df["close"]
    n = len(df)

    breakout = close > ind["prev_high_max"]
    compressed_prev = ind["width_rank"].shift(1) <= width_pct

    raw_entry = (breakout & compressed_prev).fillna(False)

    entries = pd.Series(False, index=df.index)
    entries.iloc[1:] = raw_entry.values[:-1]

    width_vals = ind["width"].to_numpy()
    stop_vals = ind["stop_low_min"].to_numpy()
    close_vals = close.to_numpy()
    entries_vals = entries.to_numpy()

    exits = np.zeros(n, dtype=bool)

    in_position = False
    w_entry = np.nan
    expanded = False

    for i in range(n):
        if not in_position and entries_vals[i]:
            in_position = True
            w_entry = width_vals[i - 1] if i > 0 and not np.isnan(width_vals[i - 1]) else width_vals[i]
            expanded = False
            continue

        if in_position:
            w_now = width_vals[i]
            stop_level = stop_vals[i]

            stop_hit = (not np.isnan(stop_level)) and (close_vals[i] < stop_level)

            if not np.isnan(w_now) and not np.isnan(w_entry):
                if w_now > w_entry:
                    expanded = True
                collapse_hit = expanded and (w_now < exit_ratio * w_entry)
            else:
                collapse_hit = False

            if stop_hit or collapse_hit:
                exits[i] = True
                in_position = False
                w_entry = np.nan
                expanded = False

    exits = pd.Series(exits, index=df.index)

    return entries, exits