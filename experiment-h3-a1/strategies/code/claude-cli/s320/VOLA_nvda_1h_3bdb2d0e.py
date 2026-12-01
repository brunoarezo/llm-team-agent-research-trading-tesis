import pandas as pd
import numpy as np

PARAM_SPACE = {
    "or_bars": (1, 4, "int"),
    "k_atr": (0.1, 2.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (2, 8, "int"),
}


def _session_day(df):
    return df.index.normalize()


def indicators(df, or_bars, k_atr, atr_n, hold_bars):
    day = _session_day(df)

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_idx = df.groupby(day).cumcount()

    or_high = pd.Series(np.nan, index=df.index)
    or_low = pd.Series(np.nan, index=df.index)

    for d, idx in df.groupby(day).groups.items():
        idx = df.index[df.index.isin(idx)]
        n = len(idx)
        if n <= or_bars:
            continue
        rng_high = df.loc[idx[:or_bars], "high"].max()
        rng_low = df.loc[idx[:or_bars], "low"].min()
        or_high.loc[idx[or_bars:]] = rng_high
        or_low.loc[idx[or_bars:]] = rng_low

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["or_high"] = or_high
    out["or_low"] = or_low
    out["bar_idx"] = bar_idx
    out["breakout_level"] = or_high + k_atr * atr
    return out


def generate_signals(df, or_bars, k_atr, atr_n, hold_bars):
    ind = indicators(df, or_bars, k_atr, atr_n, hold_bars)
    day = _session_day(df)

    n_total = len(df)
    day_sizes = df.groupby(day).size()
    last_bar_idx_of_day = day.map(day_sizes) - 1

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_valid_or = ind["or_high"].notna() & ind["breakout_level"].notna()
    not_last_bar = ind["bar_idx"] < last_bar_idx_of_day
    raw_entry_cond = (
        is_valid_or
        & not_last_bar
        & (df["close"] > ind["breakout_level"])
    )

    entered_today = {}
    in_position = False
    entry_bar_pos = -1
    entry_day = None

    close = df["close"].values
    or_low_vals = ind["or_low"].values
    or_high_vals = ind["or_high"].values
    raw_entry_vals = raw_entry_cond.values
    day_vals = day.values
    last_bar_vals = ind["bar_idx"].values
    day_last_idx_vals = last_bar_idx_of_day.values

    for i in range(n_total):
        cur_day = day_vals[i]

        if in_position:
            bars_held = i - entry_bar_pos
            stop_hit = not np.isnan(or_low_vals[i]) and close[i] < or_low_vals[i]
            is_session_end = last_bar_vals[i] >= day_last_idx_vals[i]
            time_stop = bars_held >= hold_bars
            new_day = cur_day != entry_day

            if new_day:
                # position should have been closed at prior session end already
                in_position = False
            elif stop_hit or is_session_end or time_stop:
                exits.iloc[i] = True
                in_position = False
            continue

        if entered_today.get(cur_day, False):
            continue

        if raw_entry_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_bar_pos = i
            entry_day = cur_day
            entered_today[cur_day] = True

    return entries, exits