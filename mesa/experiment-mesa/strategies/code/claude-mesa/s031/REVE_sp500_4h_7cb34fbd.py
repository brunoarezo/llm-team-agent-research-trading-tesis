import pandas as pd
import numpy as np

PARAM_SPACE = {
    "d": (20, 55, "float"),
    "g": (30, 65, "float"),
    "h": (6, 18, "int"),
}


def indicators(df, d, g, h):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    close_2_ago = close.shift(2)
    concession_bps = (close_2_ago - close) / close_2_ago * 10000.0

    bar_range = (high - low).replace(0.0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["concession_bps"] = concession_bps
    out["close_pos_in_range"] = close_pos_in_range
    return out


def generate_signals(df, d, g, h):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    index = df.index

    w = 2
    f = 0.30

    close_prev_w = close.shift(w)
    concession_ok = close <= close_prev_w * (1 - d / 10000.0)

    bar_range = (high - low).replace(0.0, np.nan)
    close_pos_in_range = (close - low) / bar_range
    absorption_ok = close_pos_in_range >= f

    is_hour_zero = pd.Series(index.hour == 0, index=index)

    entries_raw = concession_ok.fillna(False) & absorption_ok.fillna(False) & (~is_hour_zero)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_arr = close.to_numpy()
    entries_raw_arr = entries_raw.to_numpy()
    is_hour_zero_arr = is_hour_zero.to_numpy()

    in_position = False
    entry_price = np.nan
    bars_in_trade = 0
    pending_exit = False

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            target_hit = close_arr[i] >= entry_price * (1 + g / 10000.0)
            time_hit = bars_in_trade >= h
            should_exit = target_hit or time_hit or pending_exit

            if should_exit:
                if is_hour_zero_arr[i]:
                    pending_exit = True
                else:
                    exits[i] = True
                    in_position = False
                    entry_price = np.nan
                    bars_in_trade = 0
                    pending_exit = False
        else:
            if entries_raw_arr[i]:
                entries[i] = True
                in_position = True
                entry_price = close_arr[i]
                bars_in_trade = 0
                pending_exit = False

    entries = pd.Series(entries, index=index)
    exits = pd.Series(exits, index=index)

    return entries, exits