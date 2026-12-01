import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (5, 40, "int"),
    "hold_bars": (2, 8, "int"),
    "stop_pct": (0.5, 4.0, "float"),
}


def _bar_index_in_day(df):
    day_key = df.index.normalize()
    day_key_s = pd.Series(day_key, index=df.index)
    grp = day_key_s.groupby(day_key_s)
    idx = grp.cumcount()
    return idx


def indicators(df, n_ma, hold_bars, stop_pct):
    close = df["close"]

    ma = close.rolling(window=n_ma, min_periods=n_ma).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)  # Monday=0, Wednesday=2
    bar_idx_in_day = _bar_index_in_day(df)

    is_carry_day = dow.isin([0, 2])
    is_first_bar_of_day = (bar_idx_in_day == 0)

    carry_alive = close > ma

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["dow"] = dow
    out["bar_idx_in_day"] = bar_idx_in_day
    out["is_carry_day"] = is_carry_day.astype(float)
    out["is_first_bar_of_day"] = is_first_bar_of_day.astype(float)
    out["carry_alive"] = carry_alive.astype(float)
    out["close_minus_ma"] = close - ma

    return out


def generate_signals(df, n_ma, hold_bars, stop_pct):
    close = df["close"]
    n = len(df)

    ind = indicators(df, n_ma, hold_bars, stop_pct)

    ma = ind["ma"]
    dow = ind["dow"]
    bar_idx_in_day = ind["bar_idx_in_day"]

    is_carry_day = dow.isin([0, 2])
    is_first_bar_of_day = (bar_idx_in_day == 0)
    carry_alive = close > ma

    entry_signal = is_carry_day & is_first_bar_of_day & carry_alive & ma.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_arr = close.to_numpy()
    entry_arr = entry_signal.to_numpy()

    in_position = False
    entry_price = np.nan
    bars_since_entry = 0

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_arr[i]
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            price_now = close_arr[i]
            stop_hit = price_now <= entry_price * (1.0 - stop_pct / 100.0)
            time_hit = bars_since_entry >= hold_bars

            if stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                bars_since_entry = 0

    return entries, exits