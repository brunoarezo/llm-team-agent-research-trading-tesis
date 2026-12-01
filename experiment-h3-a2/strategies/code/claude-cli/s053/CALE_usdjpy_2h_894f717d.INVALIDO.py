import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_lookback": (5, 30, "int"),
    "min_move_atr": (0.1, 2.0, "float"),
    "hold_bars": (1, 12, "int"),
    "take_profit_atr": (0.5, 4.0, "float"),
}


def _compute(df, atr_lookback, min_move_atr, hold_bars, take_profit_atr):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # --- ATR (Wilder-style simple rolling mean of True Range), causal ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_lookback, min_periods=atr_lookback).mean()
    atr_pct = atr / close

    # --- Calendar structure (deterministic, not price data) ---
    weekday = pd.Series(df.index.weekday, index=df.index)
    date_key = pd.Series(df.index.date, index=df.index)
    groups = df.groupby(date_key)

    bar_num_in_day = groups.cumcount() + 1          # causal: bars seen so far today
    bars_in_day = groups["close"].transform("size")  # total bars that calendar day has
    is_last_of_day = bar_num_in_day == bars_in_day
    open_of_day = groups["open"].transform("first")  # first open of the day (known from bar 1)

    fri_mask = weekday == 4
    mon_mask = weekday == 0

    # --- Friday session return up to current bar ---
    session_return = close / open_of_day - 1.0
    entry_threshold = min_move_atr * atr_pct

    last_friday_bar = fri_mask & is_last_of_day
    # Only compare same-sign quantities: a negative session return whose
    # magnitude exceeds the ATR-scaled threshold.
    friday_entry = (last_friday_bar & (session_return < -entry_threshold)).fillna(False)

    # --- Monday exit target bar (capped at bars actually available that Monday) ---
    target_bar = np.minimum(hold_bars, bars_in_day)
    calendar_exit = (mon_mask & (bar_num_in_day == target_bar)).fillna(False)

    # --- Track the open position (entry price / entry ATR) causally via ffill ---
    price_at_entry = close.where(friday_entry).ffill()
    atr_at_entry = atr.where(friday_entry).ffill()

    flag = pd.Series(np.nan, index=df.index)
    flag[friday_entry] = 1.0
    flag[calendar_exit] = 0.0
    in_position = flag.ffill().fillna(0.0).astype(bool)

    position_return = close / price_at_entry - 1.0
    tp_threshold = take_profit_atr * (atr_at_entry / price_at_entry)
    early_tp_exit = (in_position & (position_return > tp_threshold)).fillna(False)

    exits = (calendar_exit | early_tp_exit).fillna(False)
    entries = friday_entry

    ind = pd.DataFrame(
        {
            "atr": atr,
            "atr_pct": atr_pct,
            "session_return": session_return,
            "entry_threshold": entry_threshold,
            "bar_num_in_day": bar_num_in_day.astype(float),
            "position_return": position_return,
            "tp_threshold": tp_threshold,
            "in_position": in_position.astype(int),
        },
        index=df.index,
    )

    return ind, entries, exits


def indicators(df, atr_lookback, min_move_atr, hold_bars, take_profit_atr):
    ind, _, _ = _compute(df, atr_lookback, min_move_atr, hold_bars, take_profit_atr)
    return ind


def generate_signals(df, atr_lookback, min_move_atr, hold_bars, take_profit_atr):
    _, entries, exits = _compute(df, atr_lookback, min_move_atr, hold_bars, take_profit_atr)
    return entries.astype(bool), exits.astype(bool)