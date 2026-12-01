import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k": (2.0, 5.0, "float"),
    "s": (1.0, 4.5, "float"),
    "H": (4, 24, "int"),
}


def _atr14(df):
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(14, min_periods=14).mean()


def _anchor_prev_week_close(df):
    # Semana de broker: periodo de calendario fijo (no rodante).
    week_period = df.index.to_period("W")
    week_id = pd.Series(week_period, index=df.index)

    close = df["close"]
    # Ultimo cierre observado de cada semana (usa solo datos de esa semana).
    weekly_last_close = close.groupby(week_id).last()
    # El ancla de la semana w es el ultimo cierre de la semana w-1: ya esta
    # completamente determinado antes de que empiece la semana w -> causal.
    anchor_by_week = weekly_last_close.shift(1)

    anchor = week_id.map(anchor_by_week)
    anchor.index = df.index
    return anchor


def indicators(df, k, s, H):
    atr14 = _atr14(df)
    anchor = _anchor_prev_week_close(df)
    close = df["close"]

    distance_atr = (close - anchor) / atr14

    out = pd.DataFrame(
        {
            "atr14": atr14,
            "anchor": anchor,
            "distance_atr": distance_atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k, s, H):
    close = df["close"]
    ind = indicators(df, k, s, H)
    atr14 = ind["atr14"].to_numpy()
    anchor = ind["anchor"].to_numpy()
    close_arr = close.to_numpy()
    hours = df.index.hour.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_close = np.nan
    atr_entry = np.nan
    anchor_entry = np.nan
    pending_entry_defer = False
    pending_exit_defer = False

    for i in range(n):
        c = close_arr[i]
        a = atr14[i]
        anc = anchor[i]
        is_midnight = hours[i] == 0

        if not in_position:
            if pending_entry_defer:
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_close = c
                atr_entry = a
                anchor_entry = anc
                pending_entry_defer = False
                continue

            if not np.isnan(a) and not np.isnan(anc):
                condition = c <= anc - k * a
                if condition:
                    if is_midnight:
                        pending_entry_defer = True
                    else:
                        entries[i] = True
                        in_position = True
                        entry_idx = i
                        entry_close = c
                        atr_entry = a
                        anchor_entry = anc
        else:
            if pending_exit_defer:
                exits[i] = True
                in_position = False
                pending_exit_defer = False
                entry_idx = -1
                continue

            bars_held = i - entry_idx
            cond_a = c >= anchor_entry
            cond_b = c <= entry_close - s * atr_entry
            cond_c = bars_held >= H

            if cond_a or cond_b or cond_c:
                if is_midnight:
                    pending_exit_defer = True
                else:
                    exits[i] = True
                    in_position = False
                    entry_idx = -1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits