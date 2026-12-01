import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (10, 60, "int"),
    "down_thr": (0.0, 2.0, "float"),
    "hold_bars": (2, 15, "int"),
    "atr_len": (10, 30, "int"),
    "take_mult": (0.5, 4.0, "float"),
}


def _atr(df, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    return atr


def _week_start_mask(df):
    dow = df.index.to_series(index=df.index).dt.dayofweek
    prev_dow = dow.shift(1)
    is_week_start = (dow < prev_dow)
    is_week_start = is_week_start.fillna(False)
    return is_week_start, dow


def indicators(df, ma_len, down_thr, hold_bars, atr_len, take_mult):
    close = df["close"].copy()

    ma = close.rolling(ma_len, min_periods=ma_len).mean()
    atr = _atr(df, atr_len)

    is_week_start, dow = _week_start_mask(df)

    # last bar of each previous week's close and the close ma_len bars before
    # to approximate previous week's return: compare close at the bar right
    # before week start vs close at the bar right before the previous week start.
    prev_bar_close = close.shift(1)
    prev_bar_ma = ma.shift(1)
    prev_bar_atr = atr.shift(1)

    # previous week's return approx: close of last bar of prev week vs close
    # of last bar of the week before that. We find, at each week-start index,
    # the close value at the last bar before this week (prev_bar_close) and
    # the close value at the last bar before the week prior to that.
    # Track index positions of week-start bars to compute week-over-week change.
    week_start_positions = pd.Series(np.where(is_week_start.values)[0], index=df.index[is_week_start.values])

    last_close_before_week = prev_bar_close  # close of the bar right before current bar

    # For each week-start bar, the "previous week return" = change in
    # last_close_before_week from the previous week-start occurrence to this one.
    last_close_at_week_start = last_close_before_week.where(is_week_start)
    last_close_at_week_start_ffill = last_close_at_week_start.ffill()
    prior_week_last_close = last_close_at_week_start_ffill.shift(1).where(is_week_start).ffill()
    prior_week_last_close = prior_week_last_close.where(is_week_start)

    weekly_ret_approx = (last_close_before_week - last_close_at_week_start_ffill.shift(1)) / last_close_at_week_start_ffill.shift(1)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr"] = atr
    out["is_week_start"] = is_week_start.astype(float)
    out["prev_bar_close"] = prev_bar_close
    out["prev_bar_ma"] = prev_bar_ma
    out["prev_bar_atr"] = prev_bar_atr
    out["weekly_ret_approx"] = weekly_ret_approx
    out["below_ma"] = (prev_bar_close < prev_bar_ma).astype(float)
    out["weak_week"] = (weekly_ret_approx < -down_thr * (prev_bar_atr / prev_bar_close.replace(0, np.nan))).astype(float)
    return out


def generate_signals(df, ma_len, down_thr, hold_bars, atr_len, take_mult):
    close = df["close"]
    ind = indicators(df, ma_len, down_thr, hold_bars, atr_len, take_mult)

    is_week_start = ind["is_week_start"] > 0.5
    below_ma = ind["below_ma"] > 0.5
    weak_week = ind["weak_week"] > 0.5

    entry_cond = (is_week_start & below_ma & weak_week).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    atr = ind["atr"]
    n = len(df)
    entry_positions = np.where(entry_cond.values)[0]

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    pos = 0
    entry_set = set(entry_positions.tolist())

    while pos < n:
        if not in_position:
            if pos in entry_set:
                entries.iat[pos] = True
                in_position = True
                entry_idx = pos
                entry_price = close.iat[pos]
            pos += 1
        else:
            bars_held = pos - entry_idx
            cur_close = close.iat[pos]
            cur_atr = atr.iat[entry_idx] if not pd.isna(atr.iat[entry_idx]) else np.nan
            take_profit_hit = False
            if not pd.isna(cur_atr):
                take_profit_hit = cur_close > entry_price + take_mult * cur_atr
            if bars_held >= hold_bars or take_profit_hit:
                exits.iat[pos] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
            pos += 1

    return entries, exits