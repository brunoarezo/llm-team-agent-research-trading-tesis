import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_min": (0.3, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "recover_frac": (0.2, 0.9, "float"),
    "hold_max": (3, 48, "int"),
    "stop_mult": (0.5, 4.0, "float"),
}


def _week_id(index):
    iso = index.isocalendar()
    return iso["year"].astype(int) * 100 + iso["week"].astype(int)


def _first_bar_mask(week_ids):
    week_ids = pd.Series(week_ids.values, index=week_ids.index)
    return week_ids != week_ids.shift(1)


def indicators(df, gap_min, atr_n, recover_frac, hold_max, stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    week_ids = _week_id(df.index)
    is_first_bar = _first_bar_mask(week_ids)

    # close de la ultima barra de la semana previa: el close inmediatamente
    # anterior a la primera barra de la semana actual.
    prev_week_close = close.shift(1).where(is_first_bar).ffill()

    gap = (open_ / prev_week_close) - 1.0

    atr_frac = atr / close

    bar_range = (high - low).replace(0.0, np.nan)
    close_position = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["is_first_bar"] = is_first_bar
    out["prev_week_close"] = prev_week_close
    out["gap"] = gap
    out["atr_frac"] = atr_frac
    out["close_position"] = close_position
    return out


def generate_signals(df, gap_min, atr_n, recover_frac, hold_max, stop_mult):
    ind = indicators(df, gap_min, atr_n, recover_frac, hold_max, stop_mult)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    is_first_bar = ind["is_first_bar"].fillna(False)
    gap = ind["gap"]
    atr_frac = ind["atr_frac"]
    close_position = ind["close_position"]
    prev_week_close = ind["prev_week_close"]

    valid = gap.notna() & atr_frac.notna() & close_position.notna()

    gap_condition = gap < (-gap_min * atr_frac)
    not_extending = close_position > 0.25

    entry_signal = is_first_bar & valid & gap_condition & not_extending

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_price_arr = close.values
    high_arr = high.values
    low_arr = low.values
    atr_arr = ind["atr"].values
    gap_arr = gap.values
    prev_week_close_arr = prev_week_close.values
    entry_signal_arr = entry_signal.values

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    target_price = np.nan
    stop_price = np.nan

    for i in range(n):
        if not in_position:
            if entry_signal_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = entry_price_arr[i]
                abs_gap = abs(gap_arr[i]) * prev_week_close_arr[i]
                target_price = prev_week_close_arr[i] - (1.0 - recover_frac) * abs_gap
                atr_val = atr_arr[i]
                stop_price = entry_price - stop_mult * atr_val if not np.isnan(atr_val) else -np.inf
        else:
            bars_held = i - entry_idx
            hit_target = high_arr[i] >= target_price
            hit_stop = low_arr[i] <= stop_price
            hit_time = bars_held >= hold_max

            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits