import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ini": (12, 20, "int"),
    "c": (0.5, 3.0, "float"),
    "n": (5, 30, "int"),
    "hold_bars": (5, 60, "int"),
}


def indicators(df, hora_ini, c, n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n, min_periods=n).mean()

    dow = df.index.dayofweek
    hour = df.index.hour

    is_thursday = dow == 3
    thursday_close = close.where(is_thursday)
    thursday_close_ffill = thursday_close.ffill()
    last_thursday_close = thursday_close_ffill.shift(1).where(dow != 3, thursday_close_ffill)
    last_thursday_close = thursday_close_ffill.shift(1)
    last_thursday_close = last_thursday_close.combine_first(thursday_close_ffill)

    ret_from_thursday = (close - last_thursday_close) / last_thursday_close

    drop_threshold = -c * (atr / close)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["last_thursday_close"] = last_thursday_close
    out["ret_from_thursday"] = ret_from_thursday
    out["drop_threshold"] = drop_threshold
    out["dow"] = dow
    out["hour"] = hour
    return out


def generate_signals(df, hora_ini, c, n, hold_bars):
    ind = indicators(df, hora_ini, c, n, hold_bars)

    close = df["close"]
    dow = ind["dow"]
    hour = ind["hour"]

    in_friday_window = (dow == 4) & (hour >= hora_ini) & (hour <= hora_ini + 2)

    entries = in_friday_window & (ind["ret_from_thursday"] < ind["drop_threshold"])
    entries = entries.fillna(False)

    n_bars = len(df)
    entry_idx = np.where(entries.values)[0]

    exits = pd.Series(False, index=df.index)
    last_thursday_close_vals = ind["last_thursday_close"].values
    close_vals = close.values

    for idx in entry_idx:
        target_idx = min(idx + hold_bars, n_bars - 1)

        exit_pos = target_idx
        ref_level = last_thursday_close_vals[idx]

        for j in range(idx + 1, target_idx + 1):
            if not np.isnan(ref_level) and close_vals[j] >= ref_level:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True

    return entries, exits