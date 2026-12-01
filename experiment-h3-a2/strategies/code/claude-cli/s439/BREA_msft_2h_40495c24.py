import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "buf_bps": (0.0, 30.0, "float"),
    "max_bar_idx": (1, 6, "int"),
    "ext_atr": (0.8, 3.5, "float"),
    "hold_bars": (1, 10, "int"),
    "atr_len": (5, 30, "int"),
}


def _prior_day_high(df):
    """Para cada barra, el máximo de 'high' del día hábil ANTERIOR
    (nunca del día en curso). No usa información futura."""
    day = pd.Series(df.index.normalize(), index=df.index)
    daily_high = df["high"].groupby(day.values).max()
    prior_high_by_day = daily_high.shift(1)
    return day.map(prior_high_by_day)


def _bar_idx_in_day(df):
    """Índice de la barra dentro de la sesión en curso, contado desde la
    primera barra del día (0 = apertura). Solo usa barras ya transcurridas."""
    day = pd.Series(df.index.normalize(), index=df.index)
    return day.groupby(day.values).cumcount()


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_len, min_periods=atr_len).mean()


def indicators(df, buf_bps, max_bar_idx, ext_atr, hold_bars, atr_len):
    prior_high = _prior_day_high(df)
    bar_idx = _bar_idx_in_day(df)
    atr = _atr(df, atr_len)
    bar_range = df["high"] - df["low"]

    breakout_level = prior_high * (1.0 + buf_bps / 10000.0)
    excess_bps = (df["close"] - prior_high) / prior_high * 10000.0
    range_over_atr = bar_range / atr

    out = pd.DataFrame(
        {
            "prior_day_high": prior_high,
            "breakout_level": breakout_level,
            "bar_idx_in_day": bar_idx.astype(float),
            "atr": atr,
            "bar_range": bar_range,
            "range_over_atr": range_over_atr,
            "excess_bps": excess_bps,
        },
        index=df.index,
    )
    return out


def generate_signals(df, buf_bps, max_bar_idx, ext_atr, hold_bars, atr_len):
    ind = indicators(df, buf_bps, max_bar_idx, ext_atr, hold_bars, atr_len)

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    breakout_level = ind["breakout_level"].to_numpy()
    bar_idx_in_day = ind["bar_idx_in_day"].to_numpy()
    range_over_atr = ind["range_over_atr"].to_numpy()
    prior_high_valid = ind["prior_day_high"].notna().to_numpy()
    atr_valid = ind["atr"].notna().to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0
    breakout_bar_low = np.nan

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            invalidated = close[i] < breakout_bar_low
            time_up = bars_since_entry >= hold_bars
            if invalidated or time_up:
                exits[i] = True
                in_position = False
                bars_since_entry = 0
                breakout_bar_low = np.nan
        else:
            if not (prior_high_valid[i] and atr_valid[i]):
                continue
            cond_breakout = close[i] > breakout_level[i]
            cond_timing = bar_idx_in_day[i] <= max_bar_idx
            cond_not_extended = range_over_atr[i] <= ext_atr
            if cond_breakout and cond_timing and cond_not_extended:
                entries[i] = True
                in_position = True
                bars_since_entry = 0
                breakout_bar_low = low[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s