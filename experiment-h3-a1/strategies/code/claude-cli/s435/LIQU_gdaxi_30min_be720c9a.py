import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_atr": (1.0, 3.5, "float"),
    "flush_bars": (2, 6, "int"),
    "vol_mult": (1.2, 4.0, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, drop_atr, flush_bars, vol_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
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
    atr = tr.rolling(window=14, min_periods=14).mean()

    close_flush_bars_ago = close.shift(flush_bars)
    drop_size = close_flush_bars_ago - close
    drop_threshold = drop_atr * atr

    rolling_median_vol = volume.rolling(window=100, min_periods=100).median()
    max_vol_recent = volume.rolling(window=flush_bars, min_periods=flush_bars).max()
    vol_ratio = max_vol_recent / rolling_median_vol

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    prev_close_before_drop = close.shift(flush_bars + 1)

    out = pd.DataFrame(
        {
            "atr": atr,
            "drop_size": drop_size,
            "drop_threshold": drop_threshold,
            "vol_ratio": vol_ratio,
            "close_position": close_position,
            "prev_close_before_drop": prev_close_before_drop,
        },
        index=df.index,
    )
    return out


def generate_signals(df, drop_atr, flush_bars, vol_mult, hold_bars):
    close = df["close"]

    ind = indicators(df, drop_atr, flush_bars, vol_mult, hold_bars)
    atr = ind["atr"]
    drop_size = ind["drop_size"]
    drop_threshold = ind["drop_threshold"]
    vol_ratio = ind["vol_ratio"]
    close_position = ind["close_position"]
    prev_close_before_drop = ind["prev_close_before_drop"]

    cond_drop = drop_size >= drop_threshold
    cond_volume = vol_ratio >= vol_mult
    cond_absorption = close_position > 0.33

    entries_raw = (cond_drop & cond_volume & cond_absorption).fillna(False)

    valid = atr.notna() & drop_size.notna() & vol_ratio.notna() & close_position.notna()
    entries_raw = entries_raw & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    recovery_target = np.nan

    for i in range(n):
        if not in_position:
            if entries_raw.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close.iloc[i]
                recovery_target = prev_close_before_drop.iloc[i]
        else:
            bars_held = i - entry_idx
            current_close = close.iloc[i]
            current_atr = atr.iloc[i]

            exit_now = False

            if pd.notna(recovery_target) and current_close >= recovery_target:
                exit_now = True
            elif bars_held >= hold_bars:
                exit_now = True
            elif pd.notna(current_atr) and current_close <= entry_price - current_atr:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                recovery_target = np.nan

    return entries, exits