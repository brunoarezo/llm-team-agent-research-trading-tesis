import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "comp_mult": (0.4, 0.95, "float"),
    "trend_n": (20, 100, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, atr_n, comp_mult, trend_n, hold_max):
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

    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    long_window = atr_n * 5
    atr_ref = atr.rolling(window=long_window, min_periods=long_window).mean()

    trend_ma = close.rolling(window=trend_n, min_periods=trend_n).mean()

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    compressed = atr < (comp_mult * atr_ref)
    uptrend = close > trend_ma
    upper_third = close_pos >= (2.0 / 3.0)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_ref"] = atr_ref
    out["trend_ma"] = trend_ma
    out["close_pos"] = close_pos
    out["compressed"] = compressed
    out["uptrend"] = uptrend
    out["upper_third"] = upper_third
    return out


def generate_signals(df, atr_n, comp_mult, trend_n, hold_max):
    ind = indicators(df, atr_n, comp_mult, trend_n, hold_max)

    entry_cond = (
        ind["compressed"].fillna(False)
        & ind["uptrend"].fillna(False)
        & ind["upper_third"].fillna(False)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"]
    atr = ind["atr"]
    atr_ref = ind["atr_ref"]
    trend_ma = ind["trend_ma"]

    in_position = False
    bars_in_trade = 0

    entry_vals = entry_cond.values
    close_vals = close.values
    atr_vals = atr.values
    atr_ref_vals = atr_ref.values
    trend_vals = trend_ma.values

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1

            atr_i = atr_vals[i]
            atr_ref_i = atr_ref_vals[i]
            trend_i = trend_vals[i]
            close_i = close_vals[i]

            expanded = (
                not np.isnan(atr_i)
                and not np.isnan(atr_ref_i)
                and atr_i > atr_ref_i
            )
            trend_broken = (
                not np.isnan(trend_i) and close_i < trend_i
            )
            time_up = bars_in_trade >= hold_max

            if expanded or trend_broken or time_up:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits