import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_window": (5, 40, "int"),
    "gap_min": (0.1, 1.5, "float"),
    "entry_bars": (1, 10, "int"),
    "hold_max": (4, 40, "int"),
}


def _daily_context(df, atr_window):
    """Build day-level gap/ATR context and map it back to bar level without lookahead."""
    day = pd.to_datetime(df.index).normalize()

    daily_open = df["open"].groupby(day).first()
    daily_high = df["high"].groupby(day).max()
    daily_low = df["low"].groupby(day).min()
    daily_close = df["close"].groupby(day).last()

    prev_close = daily_close.shift(1)  # close of previous trading day

    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_close).abs(),
            (daily_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_daily = tr.rolling(atr_window, min_periods=atr_window).mean()
    # ATR known at the START of the current day: excludes today's own range entirely.
    atr_prev = atr_daily.shift(1)

    gap = daily_open - prev_close
    gap_norm_daily = gap / atr_prev

    gap_norm_bar = day.map(gap_norm_daily)
    prev_close_bar = day.map(prev_close)

    bar_in_day = df.groupby(day).cumcount()

    day_vals = day.values
    is_last_bar = np.empty(len(df), dtype=bool)
    if len(df) > 0:
        is_last_bar[:-1] = day_vals[:-1] != day_vals[1:]
        is_last_bar[-1] = True

    return (
        pd.Series(gap_norm_bar, index=df.index),
        pd.Series(prev_close_bar, index=df.index),
        pd.Series(bar_in_day.values, index=df.index),
        pd.Series(is_last_bar, index=df.index),
    )


def indicators(df, atr_window, gap_min, entry_bars, hold_max):
    gap_norm, prev_close_bar, bar_in_day, is_last_bar = _daily_context(df, atr_window)

    low_prev = df["low"].shift(1)

    out = pd.DataFrame(
        {
            "gap_norm": gap_norm,
            "prev_day_close": prev_close_bar,
            "bar_in_day": bar_in_day.astype(float),
            "low_prev": low_prev,
            "close_minus_open": df["close"] - df["open"],
            "is_last_bar_of_day": is_last_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_window, gap_min, entry_bars, hold_max):
    gap_norm, prev_close_bar, bar_in_day, is_last_bar = _daily_context(df, atr_window)

    low_prev = df["low"].shift(1)

    # Candidate absorption bar: gap bajista relevante, dentro de las primeras
    # entry_bars barras de la sesion, dejando de hacer minimos nuevos y
    # cerrando por encima de su apertura.
    cand = (
        gap_norm.notna()
        & (gap_norm < -gap_min)
        & (bar_in_day < entry_bars)
        & (df["low"] > low_prev)
        & (df["close"] > df["open"])
    )

    day = pd.to_datetime(df.index).normalize()
    # Una sola entrada por sesion: quedarse solo con la primera candidata del dia.
    first_hit_rank = cand.groupby(day).cumsum()
    entries_raw = cand & (first_hit_rank == 1)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entries_raw_arr = entries_raw.to_numpy()
    prev_close_arr = prev_close_bar.to_numpy()
    close_arr = df["close"].to_numpy()
    is_last_bar_arr = is_last_bar

    in_pos = False
    entry_i = -1
    target = np.nan

    for i in range(n):
        if not in_pos:
            if entries_raw_arr[i]:
                entries[i] = True
                in_pos = True
                entry_i = i
                target = prev_close_arr[i]
        else:
            bars_held = i - entry_i
            target_hit = (not np.isnan(target)) and close_arr[i] > target
            if target_hit or bars_held >= hold_max or is_last_bar_arr[i]:
                exits[i] = True
                in_pos = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits