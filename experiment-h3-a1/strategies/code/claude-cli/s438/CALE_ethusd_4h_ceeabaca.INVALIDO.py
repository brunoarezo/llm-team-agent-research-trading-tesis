import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (0, 20, "int"),
    "exit_hour": (0, 20, "int"),
    "stop_atr_mult": (1.0, 5.0, "float"),
}


def _atr(df, period=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=period, min_periods=period).mean()


def indicators(df, entry_hour, exit_hour, stop_atr_mult):
    idx = df.index
    dow = idx.dayofweek  # Monday=0 ... Sunday=6
    hour = idx.hour

    atr14 = _atr(df, 14)

    is_friday_entry_bar = (dow == 4) & (hour == entry_hour)
    is_monday_exit_bar = (dow == 0) & (hour == exit_hour)

    out = pd.DataFrame(index=idx)
    out["atr14"] = atr14
    out["dow"] = dow
    out["hour"] = hour
    out["is_friday_entry_bar"] = is_friday_entry_bar.astype(int)
    out["is_monday_exit_bar"] = is_monday_exit_bar.astype(int)
    out["stop_level_ref"] = df["close"] - stop_atr_mult * atr14
    return out


def generate_signals(df, entry_hour, exit_hour, stop_atr_mult):
    idx = df.index
    dow = idx.dayofweek
    hour = idx.hour

    atr14 = _atr(df, 14)

    entries = pd.Series((dow == 4) & (hour == entry_hour), index=idx)

    exits = pd.Series(False, index=idx)

    entry_price = np.nan
    in_position = False

    close = df["close"].values
    entries_arr = entries.values
    n = len(idx)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                entry_price = close[i]
            continue

        # ya en posición: evaluar salida anticipada por stop
        atr_val = atr14.iloc[i]
        stop_triggered = False
        if not np.isnan(atr_val):
            stop_level = entry_price - stop_atr_mult * atr_val
            if close[i] < stop_level:
                stop_triggered = True

        scheduled_exit = (dow[i] == 0) and (hour[i] == exit_hour)

        if stop_triggered or scheduled_exit:
            exits.iloc[i] = True
            in_position = False
            entry_price = np.nan

    return entries, exits