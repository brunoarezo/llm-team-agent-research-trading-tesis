import numpy as np
import pandas as pd

PARAM_SPACE = {
    "trend_win": (50, 500, "int"),
    "contain_frac": (0.2, 0.95, "float"),
    "exp_mult": (1.0, 6.0, "float"),
    "hold_max": (20, 300, "int"),
}


def indicators(df, trend_win, contain_frac, exp_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_win, min_periods=trend_win).mean()

    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_close = close.shift(1)

    rng = high - low
    prev_rng = rng.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr50 = tr.rolling(50, min_periods=50).mean()

    trend_ok = close > sma_trend
    contain_ok = (
        (high <= prev_high)
        & (low >= prev_low)
        & (rng <= contain_frac * prev_rng)
    )

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "prev_high": prev_high,
            "prev_low": prev_low,
            "rng": rng,
            "prev_rng": prev_rng,
            "atr50": atr50,
            "trend_ok": trend_ok.astype(float),
            "contain_ok": contain_ok.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_win, contain_frac, exp_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    n = len(df)

    ind = indicators(df, trend_win, contain_frac, exp_mult, hold_max)

    sma_trend = ind["sma_trend"].to_numpy()
    prev_high = ind["prev_high"].to_numpy()
    prev_low = ind["prev_low"].to_numpy()
    rng = ind["rng"].to_numpy()
    prev_rng = ind["prev_rng"].to_numpy()
    atr50 = ind["atr50"].to_numpy()

    close_a = close.to_numpy()
    high_a = high.to_numpy()
    low_a = low.to_numpy()

    try:
        hours = df.index.hour
    except AttributeError:
        hours = np.full(n, -1)
    hours = np.asarray(hours)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Vectorized (but non-lookahead) raw entry condition: uses only data up to and
    # including bar i (previous bar values come from .shift(1), already past data).
    with np.errstate(invalid="ignore"):
        trend_ok = close_a > sma_trend
        contain_ok = (
            (high_a <= prev_high)
            & (low_a >= prev_low)
            & (rng <= contain_frac * prev_rng)
        )
        not_midnight = hours != 0
        raw_entry = trend_ok & contain_ok & not_midnight
    raw_entry = np.nan_to_num(raw_entry, nan=False).astype(bool)

    in_position = False
    entry_price = 0.0
    entry_low = 0.0
    frozen_atr = 0.0
    bars_held = 0
    pending_exit_idx = -1  # scheduled exit on a later bar because trigger was at 00:00

    start = 0
    for i in range(start, n):
        # Execute any exit that was deferred from a 00:00 trigger bar.
        if pending_exit_idx == i:
            exits[i] = True
            pending_exit_idx = -1

        if not in_position:
            if np.isfinite(sma_trend[i]) and np.isfinite(prev_rng[i]) and raw_entry[i]:
                entries[i] = True
                in_position = True
                entry_price = close_a[i]
                entry_low = low_a[i]
                frozen_atr = atr50[i] if np.isfinite(atr50[i]) else np.nan
                bars_held = 0
        else:
            bars_held += 1
            stop_cond = close_a[i] < entry_low
            target_cond = (
                np.isfinite(frozen_atr)
                and (rng[i] > exp_mult * frozen_atr)
                and (close_a[i] > entry_price)
            )
            time_cond = bars_held >= hold_max

            if stop_cond or target_cond or time_cond:
                if hours[i] == 0 and i + 1 < n:
                    pending_exit_idx = i + 1
                else:
                    exits[i] = True
                in_position = False

    # Safety: if a position stays open to the end with a deferred exit scheduled
    # beyond the array (shouldn't normally happen since we guard i+1 < n above).
    if pending_exit_idx != -1 and pending_exit_idx < n:
        exits[pending_exit_idx] = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s