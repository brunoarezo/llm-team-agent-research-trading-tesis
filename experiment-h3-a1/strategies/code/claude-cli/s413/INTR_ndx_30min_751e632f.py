import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_entrada": (9, 20, "int"),
    "umbral_caida": (0.25, 2.0, "float"),
    "ret_lookback": (10, 80, "int"),
    "hold_bars": (1, 8, "int"),
}


def _session_day(df):
    return df.index.normalize()


def _core(df, hora_entrada, ret_lookback):
    day = _session_day(df)
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    prev_high = high.shift(1)
    prev_low = low.shift(1)

    # first closed bar of each session (always a bar that already happened
    # relative to any later bar of the same day -> no lookahead)
    first_close_of_day = close.groupby(day).transform("first")

    # cumulative return from the session open to the bar right before the
    # current one, using only already-closed bars
    cumret_prev = prev_close / first_close_of_day - 1.0

    is_entry_hour = df.index.hour == hora_entrada

    # value of cumret_prev observed exactly at the fixed entry hour of each day
    entry_cumret = cumret_prev.where(is_entry_hour)
    daily_entry_cumret = entry_cumret.groupby(day).transform("first")

    # one scalar per day, then a rolling std computed strictly on PAST days
    # (today's value is excluded via shift(1) before the rolling window)
    daily_series = daily_entry_cumret.groupby(day).first()
    min_p = max(5, ret_lookback // 4)
    daily_std = daily_series.shift(1).rolling(ret_lookback, min_periods=min_p).std()

    std_lookback = pd.Series(day.map(daily_std), index=df.index, dtype=float)

    # where the previous bar's close sits inside its own high-low range
    prev_range = (prev_high - prev_low).replace(0.0, np.nan)
    quartile_pos = (prev_close - prev_low) / prev_range

    # highest high reached so far in today's session, strictly before the
    # current bar (used later as the early-exit ceiling)
    pre_entry_max_high = high.groupby(day).transform(lambda s: s.shift(1).cummax())

    out = pd.DataFrame(index=df.index)
    out["cumret_prev"] = cumret_prev
    out["std_lookback"] = std_lookback
    out["quartile_pos"] = quartile_pos
    out["pre_entry_max_high"] = pre_entry_max_high
    out["is_entry_hour"] = is_entry_hour
    return out


def indicators(df, hora_entrada, umbral_caida, ret_lookback, hold_bars):
    core = _core(df, hora_entrada, ret_lookback)
    core["umbral_caida"] = umbral_caida
    core["hold_bars"] = hold_bars
    return core


def generate_signals(df, hora_entrada, umbral_caida, ret_lookback, hold_bars):
    core = _core(df, hora_entrada, ret_lookback)

    weak_half_session = core["cumret_prev"] < (-umbral_caida * core["std_lookback"])
    low_quartile = core["quartile_pos"] <= 0.25

    entries = (core["is_entry_hour"] & weak_half_session & low_quartile).fillna(False)

    n = len(df)
    high = df["high"].to_numpy()
    ceilings = core["pre_entry_max_high"].to_numpy()

    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        ceiling = ceilings[pos]
        last_pos = min(pos + hold_bars, n - 1)
        exit_pos = last_pos
        if not np.isnan(ceiling):
            for j in range(pos + 1, last_pos + 1):
                if high[j] > ceiling:
                    exit_pos = j
                    break
        exits.iloc[exit_pos] = True

    return entries, exits