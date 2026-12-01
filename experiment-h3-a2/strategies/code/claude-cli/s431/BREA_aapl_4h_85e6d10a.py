import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "gap_min_atr": (0.0, 0.6, "float"),
    "close_pos": (0.4, 0.8, "float"),
    "hold_bars": (1, 9, "int"),
    "stop_atr": (0.5, 3.5, "float"),
}


def _session_day(index):
    return pd.Series(index.date, index=index)


def _daily_prior_high_atr(df, atr_period=14):
    day = _session_day(df.index)
    high = df["high"]
    low = df["low"]
    close = df["close"]

    daily_high = high.groupby(day).max()
    daily_low = low.groupby(day).min()
    daily_close = close.groupby(day).max() * np.nan  # placeholder, replaced below
    daily_close = close.groupby(day).last()

    prev_close = daily_close.shift(1)
    tr1 = daily_high - daily_low
    tr2 = (daily_high - prev_close).abs()
    tr3 = (daily_low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    daily_atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    prior_high = daily_high.shift(1)
    prior_atr = daily_atr.shift(1)

    day_series = day
    prior_high_bar = day_series.map(prior_high)
    prior_atr_bar = day_series.map(prior_atr)

    is_first_bar = day_series.ne(day_series.shift(1))

    return prior_high_bar, prior_atr_bar, is_first_bar


def indicators(df, gap_min_atr, close_pos, hold_bars, stop_atr):
    out = pd.DataFrame(index=df.index)

    prior_high_bar, prior_atr_bar, is_first_bar = _daily_prior_high_atr(df)

    out["prior_day_high"] = prior_high_bar
    out["daily_atr"] = prior_atr_bar
    out["is_first_bar_of_session"] = is_first_bar.astype(float)

    rng = (df["high"] - df["low"]).replace(0, np.nan)
    close_position = (df["close"] - df["low"]) / rng
    out["close_position"] = close_position

    gap_threshold = out["prior_day_high"] + gap_min_atr * out["daily_atr"]
    out["gap_threshold"] = gap_threshold

    gap_size = df["open"] - out["prior_day_high"]
    out["gap_size"] = gap_size

    bar_low = df["low"]
    stop_level = bar_low - stop_atr * out["daily_atr"]
    out["stop_level"] = stop_level

    out["hold_bars_param"] = float(hold_bars)

    return out


def generate_signals(df, gap_min_atr, close_pos, hold_bars, stop_atr):
    ind = indicators(df, gap_min_atr, close_pos, hold_bars, stop_atr)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_first = ind["is_first_bar_of_session"].fillna(0).astype(bool).to_numpy()
    open_arr = df["open"].to_numpy()
    high_arr = df["high"].to_numpy()
    low_arr = df["low"].to_numpy()
    close_arr = df["close"].to_numpy()

    prior_high = ind["prior_day_high"].to_numpy()
    gap_threshold = ind["gap_threshold"].to_numpy()
    close_position = ind["close_position"].to_numpy()
    stop_level = ind["stop_level"].to_numpy()

    signal_bar = np.zeros(n, dtype=bool)
    for i in range(n):
        if not is_first[i]:
            continue
        if np.isnan(gap_threshold[i]) or np.isnan(close_position[i]):
            continue
        gap_ok = open_arr[i] > gap_threshold[i]
        close_ok = close_arr[i] >= (low_arr[i] + close_pos * (high_arr[i] - low_arr[i]))
        if gap_ok and close_ok:
            signal_bar[i] = True

    entry_arr = np.zeros(n, dtype=bool)
    for i in range(n - 1):
        if signal_bar[i]:
            entry_arr[i + 1] = True

    in_position = False
    entry_idx = -1
    stop_price = np.nan
    hold_bars_int = int(round(hold_bars))

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_now = False
            if bars_held >= hold_bars_int:
                exit_now = True
            elif not np.isnan(stop_price) and low_arr[i] < stop_price:
                exit_now = True
            if exit_now:
                exits.iloc[i] = True
                in_position = False

        if entry_arr[i] and not in_position:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            sig_idx = i - 1
            stop_price = stop_level[sig_idx] if sig_idx >= 0 else np.nan

    return entries, exits