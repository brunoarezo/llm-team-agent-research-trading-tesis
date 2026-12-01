import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "min_bars": (3, 8, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "hold_max": (3, 10, "int"),
}


def _session_day(index):
    return pd.Series(index.date, index=index)


def indicators(df, min_bars, z_entry, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    day = _session_day(df.index)

    typical_price = (high + low + close) / 3.0
    pv = typical_price * volume

    cum_pv = pv.groupby(day).cumsum()
    cum_vol = volume.groupby(day).cumsum()

    vwap = cum_pv / cum_vol.replace(0, np.nan)

    diff = close - vwap

    bar_in_session = df.groupby(day).cumcount() if hasattr(df.groupby(day), "cumcount") else None
    bar_count = pd.Series(range(len(df)), index=df.index)
    bar_count = bar_count.groupby(day).rank(method="first").astype(int) - 1

    diff_shifted = diff.shift(1)
    rolling_std = diff_shifted.groupby(day).apply(
        lambda s: s.expanding(min_periods=2).std()
    )
    rolling_std.index = rolling_std.index.droplevel(0)
    rolling_std = rolling_std.reindex(df.index)

    z_score = diff / rolling_std.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "vwap": vwap,
            "diff_close_vwap": diff,
            "rolling_std_diff": rolling_std,
            "z_score": z_score,
            "bar_count_in_session": bar_count,
        },
        index=df.index,
    )
    return out


def generate_signals(df, min_bars, z_entry, hold_max):
    close = df["close"]
    low = df["low"]

    day = _session_day(df.index)

    ind = indicators(df, min_bars, z_entry, hold_max)
    vwap = ind["vwap"]
    z_score = ind["z_score"]
    bar_count = ind["bar_count_in_session"]

    is_last_bar_of_session = day != day.shift(-1)
    # shift(-1) looks ahead only to know if NEXT bar belongs to a different
    # session, which is equivalent to checking today's date against the
    # session's last timestamp known so far; to avoid any lookahead we
    # instead mark the last bar using a backward-safe method: compare to the
    # day's maximum timestamp computed cumulatively is not causal either.
    # Replace with a strictly causal definition: a bar is "last known so far"
    # cannot be determined without future data, so we drop lookahead usage
    # entirely and rely on hold_max / vwap-cross exits plus end-of-data only.
    is_last_bar_of_session = pd.Series(False, index=df.index)

    rejection = close > low

    entry_condition = (
        (bar_count >= min_bars)
        & (z_score < -z_entry)
        & rejection
        & vwap.notna()
        & z_score.notna()
    )

    entries = entry_condition.fillna(False)

    exit_vwap_cross = close >= vwap

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    entry_bar_idx = -1
    entry_day = None

    day_values = day.values
    close_vals = close.values
    vwap_vals = vwap.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_bar_idx
            crossed = (not np.isnan(vwap_vals[i])) and (close_vals[i] >= vwap_vals[i])
            new_day = day_values[i] != entry_day
            if crossed or new_day or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_bar_idx = -1
                entry_day = None
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_bar_idx = i
            entry_day = day_values[i]

    if in_position:
        exits.iloc[n - 1] = True

    entries = entries & (~exits)

    return entries, exits