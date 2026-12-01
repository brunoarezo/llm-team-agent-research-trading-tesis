import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z": (0.3, 2.0, "float"),
    "stop_atr": (0.5, 3.0, "float"),
    "tp_atr": (1.0, 5.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    hl = df["high"] - df["low"]
    hc = (df["high"] - prev_close).abs()
    lc = (df["low"] - prev_close).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr


def indicators(df, z, stop_atr, tp_atr):
    tr = _true_range(df)
    atr40 = tr.rolling(window=40, min_periods=40).mean()

    hours = df.index.hour
    dates = df.index.date

    date_to_idx = {}
    for i, d in enumerate(dates):
        date_to_idx.setdefault(d, []).append(i)

    n = len(df)
    close_14 = pd.Series(np.nan, index=df.index)
    close_16 = pd.Series(np.nan, index=df.index)
    block_diff = pd.Series(np.nan, index=df.index)
    threshold = pd.Series(np.nan, index=df.index)

    close_vals = df["close"].values
    atr_vals = atr40.values

    for d, idxs in date_to_idx.items():
        idx14 = [i for i in idxs if hours[i] == 14]
        idx16 = [i for i in idxs if hours[i] == 16]
        if not idx14 or not idx16:
            continue
        i14 = idx14[0]
        i16 = idx16[0]
        c14 = close_vals[i14]
        c16 = close_vals[i16]
        diff = c16 - c14
        thr = z * atr_vals[i16] if not np.isnan(atr_vals[i16]) else np.nan
        # Broadcast diagnostic values across the bars of this session,
        # only using information already available at/after the 16h bar.
        for i in idxs:
            if i >= i16:
                close_14.iloc[i] = c14
                close_16.iloc[i] = c16
                block_diff.iloc[i] = diff
                threshold.iloc[i] = thr

    out = pd.DataFrame(
        {
            "atr40": atr40,
            "close_hour14": close_14,
            "close_hour16": close_16,
            "block_diff": block_diff,
            "threshold": threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, z, stop_atr, tp_atr):
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    tr = _true_range(df)
    atr40 = tr.rolling(window=40, min_periods=40).mean()

    hours = df.index.hour
    dates = df.index.date
    close_vals = df["close"].values
    atr_vals = atr40.values

    date_to_idx = {}
    for i, d in enumerate(dates):
        date_to_idx.setdefault(d, []).append(i)

    unique_dates = sorted(date_to_idx.keys())

    position_open = False

    for d in unique_dates:
        if position_open:
            # Safety: should never happen since positions always close
            # within the same session, but guard against malformed data.
            continue

        idxs = date_to_idx[d]
        idx14 = [i for i in idxs if hours[i] == 14]
        idx16 = [i for i in idxs if hours[i] == 16]
        if not idx14 or not idx16:
            continue

        i14 = idx14[0]
        i16 = idx16[0]

        atr_at_entry = atr_vals[i16]
        if np.isnan(atr_at_entry):
            continue

        diff = close_vals[i16] - close_vals[i14]
        if diff < z * atr_at_entry:
            continue

        # Entry at close of the 16h bar.
        entries.iloc[i16] = True
        position_open = True
        entry_price = close_vals[i16]

        stop_price = entry_price - stop_atr * atr_at_entry
        tp_price = entry_price + tp_atr * atr_at_entry

        session_bars_after = [i for i in idxs if i > i16]

        exited = False
        if session_bars_after:
            last_bar_idx = idxs[-1]
            for j in session_bars_after:
                c = close_vals[j]
                is_calendar_close = hours[j] == 22
                is_last_bar = j == last_bar_idx
                if c <= stop_price or c >= tp_price or is_calendar_close or is_last_bar:
                    exits.iloc[j] = True
                    exited = True
                    position_open = False
                    break

        if not exited:
            # Degenerate case: the 16h bar was the last bar available in the
            # session, so there is no later bar to carry the exit signal.
            # Force the exit on that same bar to avoid holding overnight.
            exits.iloc[i16] = True
            position_open = False

    return entries, exits