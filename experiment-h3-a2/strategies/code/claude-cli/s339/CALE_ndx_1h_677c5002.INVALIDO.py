import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (-0.03, 0.03, "float"),
    "sma_len": (10, 60, "int"),
    "hold_bars": (1, 7, "int"),
    "take_pct": (0.003, 0.03, "float"),
}


def _weekly_context(df):
    idx = df.index
    dow = idx.dayofweek
    date = idx.normalize()

    is_new_day = pd.Series(date, index=idx).ne(pd.Series(date, index=idx).shift(1)).fillna(True)

    daily_close = df["close"].groupby(date).last()
    daily_close = daily_close.reindex(date.unique()).sort_index()

    week_id = pd.Series(date, index=idx).map(lambda d: d.isocalendar()[:2])
    is_first_day_of_week = pd.Series(week_id.values != pd.Series(week_id.values).shift(1).values,
                                      index=idx).fillna(True)

    is_monday_start = is_new_day & is_first_day_of_week

    return daily_close, is_monday_start, date


def indicators(df, umbral_ret, sma_len, hold_bars, take_pct):
    daily_close = df["close"].groupby(df.index.normalize()).last()
    daily_close = daily_close.sort_index()

    prev_week_ret = daily_close.pct_change(5).shift(1)
    daily_sma = daily_close.rolling(sma_len, min_periods=sma_len).mean().shift(1)
    prev_close = daily_close.shift(1)

    date = df.index.normalize()
    prev_week_ret_h = date.map(prev_week_ret).astype(float)
    daily_sma_h = date.map(daily_sma).astype(float)
    prev_close_h = date.map(prev_close).astype(float)

    prev_week_ret_h = pd.Series(prev_week_ret_h, index=df.index)
    daily_sma_h = pd.Series(daily_sma_h, index=df.index)
    prev_close_h = pd.Series(prev_close_h, index=df.index)

    above_sma = (prev_close_h > daily_sma_h).astype(float)
    weak_prev_week = (prev_week_ret_h < umbral_ret).astype(float)

    out = pd.DataFrame({
        "prev_week_ret": prev_week_ret_h,
        "daily_sma": daily_sma_h,
        "prev_close": prev_close_h,
        "above_sma": above_sma,
        "weak_prev_week": weak_prev_week,
    }, index=df.index)
    return out


def generate_signals(df, umbral_ret, sma_len, hold_bars, take_pct):
    ind = indicators(df, umbral_ret, sma_len, hold_bars, take_pct)

    date = df.index.normalize()
    is_new_day = pd.Series(date, index=df.index).ne(
        pd.Series(date, index=df.index).shift(1)).fillna(True)

    week_key = pd.Series(date, index=df.index).map(lambda d: (d.isocalendar()[0], d.isocalendar()[1]))
    is_new_week = week_key.ne(week_key.shift(1)).fillna(True)

    is_monday_start_bar = (is_new_day & is_new_week).to_numpy()

    setup_ok = ((ind["weak_prev_week"] > 0.5) & (ind["above_sma"] > 0.5)).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)
    close = df["close"].to_numpy()

    in_position = False
    entry_price = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            cum_ret = (close[i] - entry_price) / entry_price
            if bars_in_trade >= hold_bars or cum_ret >= take_pct:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
                entry_price = np.nan
            continue

        if is_monday_start_bar[i] and setup_ok[i]:
            entries[i] = True
            in_position = True
            entry_price = close[i]
            bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits