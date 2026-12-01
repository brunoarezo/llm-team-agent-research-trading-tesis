import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "tr_mult": (1.0, 3.5, "float"),
    "keltner_mult": (1.0, 3.0, "float"),
    "max_bars": (3, 15, "int"),
    "stop_mult": (0.5, 2.5, "float"),
}


def indicators(df, atr_period, tr_mult, keltner_mult, max_bars, stop_mult):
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

    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()
    ema20 = close.ewm(span=atr_period, adjust=False).mean()
    keltner_lower = ema20 - keltner_mult * atr

    rng = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / rng

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["ema20"] = ema20
    out["keltner_lower"] = keltner_lower
    out["close_pos_in_range"] = close_pos_in_range
    return out


def generate_signals(df, atr_period, tr_mult, keltner_mult, max_bars, stop_mult):
    ind = indicators(df, atr_period, tr_mult, keltner_mult, max_bars, stop_mult)

    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    atr = ind["atr"]
    ema20 = ind["ema20"]
    keltner_lower = ind["keltner_lower"]
    close_pos = ind["close_pos_in_range"]

    is_red = close < open_
    extreme_range = ind["tr"] > (tr_mult * atr)
    close_near_low = close_pos < 0.25
    below_keltner = close < keltner_lower

    session_ok = pd.Series(True, index=df.index)
    if isinstance(df.index, pd.DatetimeIndex):
        start_t = pd.Timestamp("09:30").time()
        end_t = pd.Timestamp("16:00").time()
        idx_time = df.index.time
        session_ok = pd.Series(
            [(t >= start_t) and (t <= end_t) for t in idx_time], index=df.index
        )

    setup = (
        is_red
        & extreme_range
        & close_near_low
        & below_keltner
        & session_ok
        & atr.notna()
        & ema20.notna()
        & keltner_lower.notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    setup_arr = setup.values
    close_arr = close.values
    ema20_arr = ema20.values
    low_arr = low.values
    atr_arr = atr.values

    in_position = False
    pending_entry = False
    bars_in_trade = 0
    entry_stop_level = np.nan

    for i in range(n):
        if pending_entry and not in_position:
            entries.iloc[i] = True
            in_position = True
            bars_in_trade = 0
            prev_i = i - 1
            entry_stop_level = low_arr[prev_i] - stop_mult * atr_arr[prev_i]
            pending_entry = False

        if in_position:
            bars_in_trade += 1
            exit_now = False

            if close_arr[i] > ema20_arr[i]:
                exit_now = True
            elif bars_in_trade >= max_bars:
                exit_now = True
            elif not np.isnan(entry_stop_level) and close_arr[i] < entry_stop_level:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                pending_entry = False
                continue

        if not in_position and not pending_entry:
            if setup_arr[i]:
                pending_entry = True

    return entries, exits