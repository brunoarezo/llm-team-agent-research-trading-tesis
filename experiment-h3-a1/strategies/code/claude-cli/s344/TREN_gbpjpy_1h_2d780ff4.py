import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "fin_asia": (4, 10, "int"),
    "margen_rup": (0.05, 1.0, "float"),
    "atr_n": (7, 30, "int"),
    "ma_n": (10, 100, "int"),
    "hold_max": (6, 48, "int"),
}


def _session_asia_levels(df, fin_asia):
    hours = df.index.hour
    asia_mask = hours < fin_asia
    date = df.index.normalize()

    asia_high = df["high"].where(asia_mask)
    asia_low = df["low"].where(asia_mask)

    grp_high = asia_high.groupby(date).transform(
        lambda s: s.expanding().max()
    )
    grp_low = asia_low.groupby(date).transform(
        lambda s: s.expanding().min()
    )

    # Propagate last known asian high/low of the day forward to post-asia bars
    day_asia_high = grp_high.groupby(date).ffill()
    day_asia_low = grp_low.groupby(date).ffill()

    return day_asia_high, day_asia_low, date


def indicators(df, fin_asia, margen_rup, atr_n, ma_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    asia_high, asia_low, date = _session_asia_levels(df, fin_asia)

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    hours = df.index.hour
    is_post_asia = hours >= fin_asia

    breakout_level = asia_high + margen_rup * atr
    breakout_signal = (close > breakout_level) & is_post_asia & ma.notna() & atr.notna()

    out = pd.DataFrame(index=df.index)
    out["asia_high"] = asia_high
    out["asia_low"] = asia_low
    out["atr"] = atr
    out["ma"] = ma
    out["breakout_level"] = breakout_level
    out["is_post_asia"] = is_post_asia.astype(float)
    out["breakout_signal"] = breakout_signal.astype(float)
    out["entry_day"] = date.astype("int64").astype(float)

    return out


def generate_signals(df, fin_asia, margen_rup, atr_n, ma_n, hold_max):
    ind = indicators(df, fin_asia, margen_rup, atr_n, ma_n, hold_max)

    close = df["close"]
    asia_high = ind["asia_high"]
    ma = ind["ma"]
    is_post_asia = ind["is_post_asia"] > 0.5
    breakout_level = ind["breakout_level"]

    date = df.index.normalize()
    date_codes = date.values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    asia_high_vals = asia_high.values
    breakout_level_vals = breakout_level.values
    ma_vals = ma.values
    post_asia_vals = is_post_asia.values

    in_position = False
    entry_idx = -1
    entry_date = None
    exit_deadline_date = None
    bars_in_pos = 0
    already_entered_today = {}

    for i in range(n):
        cur_date = date_codes[i]

        if in_position:
            bars_in_pos += 1
            failed = close_vals[i] < asia_high_vals[entry_idx]
            end_of_window = (cur_date > exit_deadline_date) or (
                cur_date == exit_deadline_date and (
                    i == n - 1 or date_codes[i + 1] != cur_date
                )
            )
            timed_out = bars_in_pos >= hold_max

            if failed or end_of_window or timed_out:
                exits[i] = True
                in_position = False
                entry_idx = -1
                bars_in_pos = 0
            continue

        if not post_asia_vals[i]:
            continue
        if np.isnan(breakout_level_vals[i]) or np.isnan(ma_vals[i]) or np.isnan(asia_high_vals[i]):
            continue
        if already_entered_today.get(cur_date, False):
            continue

        cond = (close_vals[i] > breakout_level_vals[i]) and (close_vals[i] > ma_vals[i])
        if cond:
            entries[i] = True
            already_entered_today[cur_date] = True
            in_position = True
            entry_idx = i
            bars_in_pos = 0
            # deadline: last bar of the day AFTER entry day
            exit_deadline_date = cur_date + np.timedelta64(1, "D")

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)