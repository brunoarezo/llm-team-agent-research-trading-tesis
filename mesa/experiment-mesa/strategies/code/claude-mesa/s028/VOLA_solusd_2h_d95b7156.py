import pandas as pd
import numpy as np

PARAM_SPACE = {
    "g": (1.5, 3.0, "float"),
    "perf_min": (0.4, 1.8, "float"),
    "f": (0.3, 0.65, "float"),
    "h": (6, 10, "int"),
}


def indicators(df, g, perf_min, f, h):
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

    atr = tr.rolling(60).mean().shift(1)

    bar_range = high - low

    range_ratio = bar_range / atr
    perforation = (prev_close - low) / atr
    with np.errstate(divide="ignore", invalid="ignore"):
        wick_recovery = (close - low) / bar_range
    wick_recovery = wick_recovery.replace([np.inf, -np.inf], np.nan)

    early_exit_level = prev_close + 0.5 * bar_range
    fail_exit_level = low

    out = pd.DataFrame(
        {
            "atr": atr,
            "bar_range": bar_range,
            "range_ratio": range_ratio,
            "perforation": perforation,
            "wick_recovery": wick_recovery,
            "early_exit_level": early_exit_level,
            "fail_exit_level": fail_exit_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, g, perf_min, f, h):
    ind = indicators(df, g, perf_min, f, h)

    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    atr = ind["atr"]
    bar_range = ind["bar_range"]

    not_midnight = df.index.hour != 0

    cond_range = bar_range >= g * atr
    cond_perf = low <= (prev_close - perf_min * atr)
    cond_wick = close >= (low + f * bar_range)

    valid = atr.notna() & bar_range.notna() & prev_close.notna() & (bar_range > 0)

    entry_signal = (
        cond_range & cond_perf & cond_wick & valid & not_midnight
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_prev_close = np.nan
    entry_low = np.nan
    entry_bar_range = np.nan

    entry_positions = np.where(entry_signal.values)[0]
    entry_set = set(entry_positions.tolist())

    for i in range(n):
        if not in_position:
            if i in entry_set:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_prev_close = prev_close.iloc[i]
                entry_low = low.iloc[i]
                entry_bar_range = bar_range.iloc[i]
        else:
            bars_held = i - entry_idx
            c = close.iloc[i]

            early_exit_level = entry_prev_close + 0.5 * entry_bar_range
            fail_level = entry_low

            do_exit = False

            if c <= fail_level:
                do_exit = True
            elif c >= early_exit_level:
                do_exit = True
            elif bars_held >= h:
                do_exit = True

            if do_exit:
                # Si la barra de salida es la de medianoche (00:00), se pospone
                if df.index[i].hour == 0 and i + 1 < n:
                    continue
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits