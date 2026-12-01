import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "range_mult": (1.2, 3.0, "float"),
    "tick_percentile": (50.0, 95.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, atr_period, range_mult, tick_percentile, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_period, min_periods=atr_period).mean().shift(1)

    bar_range = (high - low).replace(0, np.nan)

    lower_wick = np.minimum(open_, close) - low
    lower_wick_ratio = lower_wick / bar_range

    mid_point = low + 0.5 * bar_range
    close_above_mid = close - mid_point

    volume_rank = (
        volume.rolling(atr_period, min_periods=atr_period)
        .apply(lambda x: (x.rank(pct=True).iloc[-1]) * 100.0, raw=False)
    )

    out = pd.DataFrame(
        {
            "atr": atr,
            "bar_range": bar_range,
            "range_vs_atr": bar_range / atr,
            "lower_wick_ratio": lower_wick_ratio,
            "close_above_mid": close_above_mid,
            "volume_rank_pct": volume_rank,
            "entry_high": high,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_period, range_mult, tick_percentile, hold_bars):
    ind = indicators(df, atr_period, range_mult, tick_percentile, hold_bars)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_last_bar_of_day = df.index.to_series().dt.date.ne(
        df.index.to_series().dt.date.shift(-1)
    )

    cond_range = ind["range_vs_atr"] >= range_mult
    cond_wick = ind["lower_wick_ratio"] >= 0.5
    cond_close_mid = ind["close_above_mid"] > 0
    cond_volume = ind["volume_rank_pct"] >= tick_percentile

    raw_entry_signal = (
        cond_range & cond_wick & cond_close_mid & cond_volume
    ).fillna(False)

    in_position = False
    entry_idx = -1
    entry_high_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            price_high = df["high"].iloc[i]
            hit_target = price_high >= entry_high_level
            end_of_day = is_last_bar_of_day.iloc[i - 1] if i > 0 else False
            time_exit = bars_held >= hold_bars

            if hit_target or time_exit or end_of_day:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_high_level = np.nan
                continue

        if not in_position and raw_entry_signal.iloc[i]:
            if not is_last_bar_of_day.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_high_level = ind["entry_high"].iloc[i]

    if in_position and n > 0:
        exits.iloc[-1] = True

    return entries, exits