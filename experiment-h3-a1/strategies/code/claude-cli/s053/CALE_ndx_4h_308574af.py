import pandas as pd
import numpy as np

PARAM_SPACE = {
    "m": (5, 30, "int"),
    "p_bajo": (10.0, 50.0, "float"),
    "lookback": (100, 400, "int"),
    "hold_bars": (2, 15, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _rolling_percentile(s, window):
    def _pct(x):
        return (x <= x[-1]).sum() / len(x) * 100.0
    return s.rolling(window=window, min_periods=window).apply(_pct, raw=True)


def indicators(df, m, p_bajo, lookback, hold_bars):
    tr = _true_range(df)
    atr_m = tr.rolling(window=m, min_periods=m).mean()
    atr_percentile = _rolling_percentile(atr_m, lookback)

    idx = df.index
    week_key = idx.isocalendar().year.astype(str) + "-W" + idx.isocalendar().week.astype(str)
    week_key = pd.Series(week_key.values, index=idx)
    first_bar_of_week = week_key.ne(week_key.shift(1)).astype(float)
    first_bar_of_week.iloc[0] = 0.0

    high_m = df["high"].rolling(window=m, min_periods=m).max()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_m"] = atr_m
    out["atr_percentile"] = atr_percentile
    out["first_bar_of_week"] = first_bar_of_week
    out["high_m"] = high_m
    return out


def generate_signals(df, m, p_bajo, lookback, hold_bars):
    ind = indicators(df, m, p_bajo, lookback, hold_bars)

    compressed_prior = (ind["atr_percentile"].shift(1) < p_bajo).fillna(False)
    is_first_bar_of_week = ind["first_bar_of_week"].fillna(0.0).astype(bool)

    entries = (is_first_bar_of_week & compressed_prior).fillna(False)

    target_level_prior = ind["high_m"].shift(1)
    target_hit = (df["close"] > target_level_prior).fillna(False)

    time_exit = entries.shift(hold_bars, fill_value=False)

    exits = (time_exit | target_hit).fillna(False)
    exits = exits & ~entries

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits