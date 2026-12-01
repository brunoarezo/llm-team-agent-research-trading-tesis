import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_high": (10, 50, "int"),
    "b_atr": (0.1, 1.0, "float"),
    "hold": (6, 25, "int"),
}

TRADE_HOURS = {8, 12, 16}
HARD_CAP_BARS = 32
NO_TRADE_HOUR = 0
POSTPONE_HOUR = 4


def indicators(df, k_high, b_atr, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr20 = tr.rolling(window=20, min_periods=20).mean()
    atr20_pct = (atr20 / close) * 100.0

    level = high.shift(1).rolling(window=k_high, min_periods=k_high).max()

    upper_thresh = level + b_atr * (atr20_pct / 100.0) * close
    lower_thresh = level - b_atr * (atr20_pct / 100.0) * close

    out = pd.DataFrame(index=df.index)
    out["atr20_pct"] = atr20_pct
    out["level"] = level
    out["upper_thresh"] = upper_thresh
    out["lower_thresh"] = lower_thresh
    out["close"] = close
    return out


def generate_signals(df, k_high, b_atr, hold):
    idx = df.index
    n = len(idx)
    close = df["close"]
    high = df["high"]

    ind = indicators(df, k_high, b_atr, hold)
    level = ind["level"]
    upper_thresh = ind["upper_thresh"]
    lower_thresh = ind["lower_thresh"]

    try:
        hours = idx.hour
    except AttributeError:
        hours = pd.Series(pd.to_datetime(idx)).dt.hour.values

    hours = pd.Series(hours, index=idx)
    tradable = hours.isin(TRADE_HOURS)

    # Condition 1: breakout
    cond_break = close >= upper_thresh

    # Condition 2: first assault - level not exceeded in any of 3 previous bars
    exceeded = high > level
    exceeded_any_prev3 = (
        exceeded.shift(1).fillna(False).astype(bool)
        | exceeded.shift(2).fillna(False).astype(bool)
        | exceeded.shift(3).fillna(False).astype(bool)
    )
    cond_first_assault = ~exceeded_any_prev3

    valid = level.notna() & upper_thresh.notna() & lower_thresh.notna()

    raw_entry_signal = cond_break & cond_first_assault & tradable & valid

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    close_vals = close.values
    lower_vals = lower_thresh.values
    hours_vals = hours.values
    tradable_vals = tradable.values
    raw_entry_vals = raw_entry_signal.values

    position_open = False
    entry_pos = -1

    def next_tradable_pos(pos):
        # if bar at pos is NO_TRADE_HOUR, postpone exit to POSTPONE_HOUR bar
        # bars are sequential; if this bar's hour is 0, move forward until
        # we find the bar whose hour == POSTPONE_HOUR (the 04:00 close),
        # but never move beyond available data.
        p = pos
        if p >= n:
            return n - 1
        if hours_vals[p] == NO_TRADE_HOUR:
            q = p + 1
            while q < n and hours_vals[q] != POSTPONE_HOUR:
                q += 1
            if q < n:
                return q
            else:
                return n - 1
        return p

    i = 0
    while i < n:
        if not position_open:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                position_open = True
                entry_pos = i
            i += 1
            continue
        else:
            # position open since entry_pos; evaluate exit at this bar i
            bars_since_entry = i - entry_pos
            exit_reason = False

            # rule (b) invalidation: close falls below lower_thresh
            if not np.isnan(lower_vals[i]) and close_vals[i] < lower_vals[i]:
                exit_reason = True

            # rule (a) time exit: at close of bar entry_pos + hold
            if bars_since_entry >= hold:
                exit_reason = True

            # rule (c) hard cap
            if bars_since_entry >= HARD_CAP_BARS:
                exit_reason = True

            if exit_reason:
                exit_pos = next_tradable_pos(i)
                exits.iloc[exit_pos] = True
                position_open = False
                entry_pos = -1
                i = exit_pos + 1
                continue
            else:
                i += 1
                continue

    # if position still open at end of data, close at last bar
    if position_open and entry_pos >= 0:
        exits.iloc[n - 1] = True

    return entries, exits