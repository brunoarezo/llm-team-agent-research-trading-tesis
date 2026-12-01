import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_er": (10, 80, "int"),
    "n_z": (20, 120, "int"),
    "chop_min": (0.3, 0.9, "float"),
    "z_min": (0.5, 3.0, "float"),
    "stop_atr": (1.0, 4.0, "float"),
}

_MAX_HOLD_BARS = 9
_ATR_PERIOD = 14


def indicators(df, n_er, n_z, chop_min, z_min, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    diff1_abs = close.diff().abs()
    sum_abs_diff = diff1_abs.rolling(n_er).sum()
    price_diff_n = (close - close.shift(n_er)).abs()
    er = price_diff_n / sum_abs_diff.replace(0.0, np.nan)
    chop = 1.0 - er

    sma_z = close.rolling(n_z).mean()
    std_z = close.rolling(n_z).std()
    z = (close - sma_z) / std_z.replace(0.0, np.nan)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(_ATR_PERIOD).mean()

    out = pd.DataFrame(
        {
            "er": er,
            "chop": chop,
            "z": z,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_er, n_z, chop_min, z_min, stop_atr):
    ind = indicators(df, n_er, n_z, chop_min, z_min, stop_atr)
    chop = ind["chop"]
    z = ind["z"]
    atr = ind["atr"]
    close = df["close"]
    opens = df["open"]

    n = len(df)
    hours = df.index.hour

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    scheduled_entry = None
    pending_entry_atr = None

    scheduled_exit = None

    in_position = False
    stop_level = None
    bars_in_pos = 0

    for t in range(n):
        if scheduled_entry == t:
            entries[t] = True
            in_position = True
            entry_price = opens.iloc[t]
            stop_level = entry_price - stop_atr * pending_entry_atr
            bars_in_pos = 0
            scheduled_entry = None
            pending_entry_atr = None
            continue

        if scheduled_exit == t:
            exits[t] = True
            in_position = False
            scheduled_exit = None
            stop_level = None
            continue

        if in_position:
            bars_in_pos += 1

            z_t = z.iloc[t]
            close_t = close.iloc[t]

            cond_meanrevert = (not pd.isna(z_t)) and z_t >= 0.0
            cond_stop = (not pd.isna(close_t)) and (close_t < stop_level)
            cond_timeout = bars_in_pos >= _MAX_HOLD_BARS

            if cond_meanrevert or cond_stop or cond_timeout:
                exec_idx = t + 1
                if exec_idx < n:
                    if hours[exec_idx] == 0:
                        exec_idx2 = t + 2
                        exec_idx = exec_idx2 if exec_idx2 < n else None
                else:
                    exec_idx = None
                if exec_idx is not None:
                    scheduled_exit = exec_idx
            continue

        if scheduled_entry is None:
            chop_t = chop.iloc[t]
            z_t = z.iloc[t]
            if (
                (not pd.isna(chop_t))
                and (not pd.isna(z_t))
                and chop_t >= chop_min
                and z_t <= -z_min
            ):
                candidate = t + 1
                if candidate < n:
                    if hours[candidate] == 0:
                        z_next = z.iloc[t + 1] if (t + 1) < n else np.nan
                        candidate2 = t + 2
                        if (
                            candidate2 < n
                            and not pd.isna(z_next)
                            and z_next <= -z_min
                        ):
                            candidate = candidate2
                        else:
                            candidate = None
                    if candidate is not None and candidate < n:
                        scheduled_entry = candidate
                        pending_entry_atr = atr.iloc[t]
                else:
                    pass

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s