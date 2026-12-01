import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "block_hour": (0, 20, "int"),
    "range_mult": (0.5, 3.0, "float"),
    "close_pos": (0.5, 0.95, "float"),
    "atr_len": (5, 80, "int"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, block_hour, range_mult, close_pos, atr_len, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    # Snap arbitrary optimizer hours onto the 4h grid {0,4,8,12,16,20}
    grid_hour = (int(round(block_hour / 4.0)) % 6) * 4
    bar_hour = pd.Series(df.index.hour, index=df.index)
    is_block = bar_hour == grid_hour

    rng = high - low
    rng_safe = rng.replace(0.0, np.nan)
    close_pos_val = (close - low) / rng_safe

    expansion = rng > (range_mult * atr)
    bullish = close > open_
    close_pos_ok = close_pos_val >= close_pos

    block_close = close.where(is_block)
    # one trading day later on a 4h grid == 6 bars ahead
    prev_block_close = block_close.shift(6)
    higher_than_prev_day = block_close > prev_block_close

    signal_block = (
        is_block
        & expansion.fillna(False)
        & bullish
        & close_pos_ok.fillna(False)
        & higher_than_prev_day.fillna(False)
    )

    low_signal = low.where(signal_block).ffill()

    out = pd.DataFrame(
        {
            "atr": atr,
            "block_range": rng.where(is_block),
            "close_pos_val": close_pos_val.where(is_block),
            "block_close": block_close,
            "prev_block_close": prev_block_close,
            "signal_block": signal_block.astype(bool),
            "low_signal": low_signal,
        },
        index=df.index,
    )
    return out


def generate_signals(df, block_hour, range_mult, close_pos, atr_len, hold_bars):
    ind = indicators(df, block_hour, range_mult, close_pos, atr_len, hold_bars)

    signal_block = ind["signal_block"]
    # entry is the bar right after the London block that generated the signal
    entries = signal_block.shift(1).fillna(False).astype(bool)
    low_signal = ind["low_signal"]

    n = len(df)
    close = df["close"]
    exits = pd.Series(False, index=df.index)

    in_pos = False
    bars_held = 0
    entry_low = np.nan

    for i in range(n):
        if in_pos:
            bars_held += 1
            c = close.iat[i]
            early = (not np.isnan(entry_low)) and (c < entry_low)
            timed_out = bars_held >= hold_bars
            if early or timed_out:
                exits.iat[i] = True
                in_pos = False
                entry_low = np.nan

        if (not in_pos) and bool(entries.iat[i]):
            in_pos = True
            bars_held = 0
            entry_low = low_signal.iat[i]

    return entries, exits