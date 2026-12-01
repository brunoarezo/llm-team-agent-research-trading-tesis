import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_dn": (2, 6, "int"),
    "drop_atr": (0.3, 1.6, "float"),
    "atr_n": (10, 60, "int"),
    "hold_bars": (1, 8, "int"),
}


def _atr(df, atr_n):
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
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr


def _prev_broker_day_close(df):
    day = df.index.normalize()
    day_series = pd.Series(day, index=df.index)
    close = df["close"]
    last_close_per_day = close.groupby(day_series).transform("last")
    day_codes = day_series.factorize()[0]
    day_codes = pd.Series(day_codes, index=df.index)
    last_close_by_code = pd.Series(last_close_per_day.values, index=day_codes.values)
    last_close_by_code = last_close_by_code.groupby(level=0).first()
    prev_day_close = day_codes.map(lambda c: last_close_by_code.get(c - 1, np.nan))
    prev_day_close.index = df.index
    return prev_day_close.astype(float)


def indicators(df, n_dn, drop_atr, atr_n, hold_bars):
    close = df["close"]

    atr = _atr(df, atr_n)
    atr_prev = atr.shift(1)

    close_prev_day = _prev_broker_day_close(df)

    is_down = (close < close.shift(1)).astype(float)
    down_count = is_down.rolling(4, min_periods=4).sum()

    drop_level = close_prev_day - drop_atr * atr_prev
    drop_distance = close_prev_day - close

    hour = df.index.hour

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["atr_prev"] = atr_prev
    out["close_prev_day"] = close_prev_day
    out["down_count_4"] = down_count
    out["drop_level"] = drop_level
    out["drop_distance"] = drop_distance
    out["hour"] = hour
    return out


def generate_signals(df, n_dn, drop_atr, atr_n, hold_bars):
    close = df["close"]
    n = len(df)

    ind = indicators(df, n_dn, drop_atr, atr_n, hold_bars)
    hour = ind["hour"].values
    down_count = ind["down_count_4"].values
    close_prev_day = ind["close_prev_day"].values
    drop_level = ind["drop_level"].values
    close_vals = close.values

    operable_hours = (hour == 16) | (hour == 20)

    persistence_ok = down_count >= n_dn
    depth_ok = ~np.isnan(drop_level) & (close_vals <= drop_level)
    base_cond = operable_hours & persistence_ok & depth_ok & ~np.isnan(close_prev_day)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    exit_target_close = np.nan
    operable_bars_since_entry = 0

    for t in range(n):
        is_midnight = hour[t] == 0

        if in_position:
            if not is_midnight:
                operable_bars_since_entry += 1
                hit_hold = operable_bars_since_entry >= hold_bars
                hit_target = close_vals[t] > exit_target_close
                if hit_hold or hit_target:
                    exits[t] = True
                    in_position = False
                    exit_target_close = np.nan
                    operable_bars_since_entry = 0
            continue

        if not is_midnight and base_cond[t]:
            entries[t] = True
            in_position = True
            exit_target_close = close_prev_day[t]
            operable_bars_since_entry = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s