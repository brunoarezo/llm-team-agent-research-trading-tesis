import pandas as pd
import numpy as np

PARAM_SPACE = {
    "g_min": (0.15, 0.8, "float"),
    "g_max": (1.5, 4.0, "float"),
    "f": (0.1, 0.6, "float"),
    "hold_bars": (2, 20, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, g_min, g_max, f, hold_bars):
    idx = df.index
    session = _session_id(idx)

    is_first_bar = session.ne(session.shift(1)).fillna(True)
    is_last_bar = session.ne(session.shift(-1)).fillna(True)

    day_close = df["close"].copy()
    day_close[~is_last_bar] = np.nan
    day_close = day_close.ffill()
    prev_day_close = day_close.shift(1)
    prev_day_close[is_first_bar] = prev_day_close.reindex(idx)[is_first_bar]

    # true range per bar, then daily ATR(14) built only from completed prior days
    prev_close_bar = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close_bar).abs(),
        (df["low"] - prev_close_bar).abs(),
    ], axis=1).max(axis=1)

    day_range = tr.copy()
    day_range[~is_last_bar] = np.nan
    daily_atr = day_range.ffill().rolling(14, min_periods=5).mean()
    atr_prev = daily_atr.shift(1)
    atr_prev = atr_prev.ffill()

    first_open = df["open"].copy()
    first_open[~is_first_bar] = np.nan
    first_open = first_open.ffill()

    prev_close_level = df["close"].copy()
    prev_close_level[~is_last_bar] = np.nan
    prev_close_level = prev_close_level.shift(1).ffill()

    gap = (first_open - prev_close_level) / atr_prev.replace(0, np.nan)
    gap_at_open = gap.copy()
    gap_at_open[~is_first_bar] = np.nan
    gap_at_open = gap_at_open.ffill()

    first_high = df["high"].copy()
    first_high[~is_first_bar] = np.nan
    first_high = first_high.ffill()
    first_low = df["low"].copy()
    first_low[~is_first_bar] = np.nan
    first_low = first_low.ffill()
    first_close = df["close"].copy()
    first_close[~is_first_bar] = np.nan
    first_close = first_close.ffill()

    rng = (first_high - first_low).replace(0, np.nan)
    absorb_level = first_low + f * rng
    absorbed = first_close > absorb_level

    bar_in_day = df.groupby(session).cumcount()

    out = pd.DataFrame(index=idx)
    out["gap_norm"] = gap_at_open
    out["atr_prev"] = atr_prev
    out["prev_close_level"] = prev_close_level
    out["first_close"] = first_close
    out["absorb_level"] = absorb_level
    out["absorbed"] = absorbed.astype(float)
    out["is_first_bar"] = is_first_bar.astype(float)
    out["is_second_bar"] = (bar_in_day == 1).astype(float)
    out["is_last_bar"] = is_last_bar.astype(float)
    out["bar_in_day"] = bar_in_day.astype(float)
    out["gap_condition"] = ((-g_max <= gap_at_open) & (gap_at_open <= -g_min)).astype(float)
    return out


def generate_signals(df, g_min, g_max, f, hold_bars):
    ind = indicators(df, g_min, g_max, f, hold_bars)
    idx = df.index

    is_second_bar = ind["is_second_bar"] > 0
    is_last_bar = ind["is_last_bar"] > 0
    gap_ok = ind["gap_condition"] > 0
    absorbed_ok = ind["absorbed"] > 0

    entries = is_second_bar & gap_ok & absorbed_ok

    gap_closed = df["close"] >= ind["prev_close_level"]

    bars_since_entry = pd.Series(np.nan, index=idx)
    in_position = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    active = False
    bars_held = 0
    for i in range(len(idx)):
        if active:
            bars_held += 1
            should_exit = bool(gap_closed.iloc[i]) or (bars_held >= hold_bars) or bool(is_last_bar.iloc[i])
            if should_exit:
                exits.iloc[i] = True
                active = False
                bars_held = 0
        if bool(entries.iloc[i]) and not active:
            active = True
            bars_held = 0

    return entries, exits