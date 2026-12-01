import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lenta": (80, 300, "int"),
    "n_corta": (10, 40, "int"),
    "slope_lookback_frac": (0.3, 0.7, "float"),
    "min_weak_bars": (2, 6, "int"),
    "hold_max": (20, 120, "int"),
}


def indicators(df, n_lenta, n_corta, slope_lookback_frac, min_weak_bars, hold_max):
    close = df["close"]

    ma_lenta = close.rolling(window=n_lenta, min_periods=n_lenta).mean()
    ma_corta = close.rolling(window=n_corta, min_periods=n_corta).mean()

    lb = max(1, int(round(n_lenta * slope_lookback_frac)))
    ma_lenta_ref = ma_lenta.shift(lb)
    ma_lenta_slope = ma_lenta - ma_lenta_ref

    close_above_lenta = (close > ma_lenta).astype(float)
    close_below_corta = (close < ma_corta).astype(float)

    weak_streak = close_below_corta.groupby(
        (close_below_corta != close_below_corta.shift()).cumsum()
    ).cumsum()
    weak_streak = weak_streak.where(close_below_corta == 1, 0.0)

    out = pd.DataFrame(index=df.index)
    out["ma_lenta"] = ma_lenta
    out["ma_corta"] = ma_corta
    out["ma_lenta_slope"] = ma_lenta_slope
    out["close_above_lenta"] = close_above_lenta
    out["close_below_corta"] = close_below_corta
    out["weak_streak"] = weak_streak
    return out


def generate_signals(df, n_lenta, n_corta, slope_lookback_frac, min_weak_bars, hold_max):
    close = df["close"]
    ind = indicators(df, n_lenta, n_corta, slope_lookback_frac, min_weak_bars, hold_max)

    ma_lenta = ind["ma_lenta"]
    ma_corta = ind["ma_corta"]
    ma_lenta_slope = ind["ma_lenta_slope"]
    weak_streak = ind["weak_streak"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    valid = ma_lenta.notna() & ma_corta.notna() & ma_lenta_slope.notna()

    for i in range(n):
        if not valid.iloc[i]:
            if in_position:
                bars_in_trade += 1
            continue

        c = close.iloc[i]
        mal = ma_lenta.iloc[i]
        mac = ma_corta.iloc[i]
        slope = ma_lenta_slope.iloc[i]
        weak = weak_streak.iloc[i]

        structure_intact = (slope > 0.0) and (c > mal)

        if not in_position:
            if structure_intact and (c < mac) and (weak >= min_weak_bars):
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            structure_broken = c < mal
            back_above_short = c > mac
            time_stop = bars_in_trade >= hold_max

            if structure_broken or back_above_short or time_stop:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits