import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "open_bars": (2, 6, "int"),
    "open_ret_thresh": (0.001, 0.02, "float"),
    "act_thresh": (0.5, 1.2, "float"),
    "hold_bars": (1, 12, "int"),
}

_LOOKBACK_DAYS = 20
_MIN_PERIODS = 10


def _build_day_table(df, open_bars):
    """Construye estadisticas por dia a partir del tramo de apertura ya
    cerrado (bar_pos == open_bars-1), sin usar informacion futura."""
    day_key = df.index.normalize()
    bar_pos = df.groupby(day_key).cumcount()

    day_open_full = df.groupby(day_key)["open"].transform("first")
    day_low_full_series = df.groupby(day_key)["low"].min()

    seg_mask = bar_pos < open_bars
    seg_activity = df.loc[seg_mask, "volume"].groupby(day_key[seg_mask]).sum()
    seg_low = df.loc[seg_mask, "low"].groupby(day_key[seg_mask]).min()

    entry_mask = bar_pos == (open_bars - 1)
    entry_close = df.loc[entry_mask, "close"].groupby(day_key[entry_mask]).first()
    entry_day_open = df.loc[entry_mask, "open"].groupby(day_key[entry_mask]).first()
    # day_open como el open de la PRIMERA barra del dia (sesion), no la barra de entrada
    day_open_first = df.groupby(day_key)["open"].first()

    day_table = pd.DataFrame(index=day_low_full_series.index)
    day_table["day_open"] = day_open_first
    day_table["day_low_full"] = day_low_full_series
    day_table["seg_activity"] = seg_activity
    day_table["seg_low"] = seg_low
    day_table["entry_close"] = entry_close

    day_table["open_ret"] = (day_table["entry_close"] - day_table["day_open"]) / day_table["day_open"]
    day_table["avg_activity_20"] = (
        day_table["seg_activity"].shift(1).rolling(_LOOKBACK_DAYS, min_periods=_MIN_PERIODS).mean()
    )
    day_table["prev_day_low"] = day_table["day_low_full"].shift(1)
    day_table["activity_ratio"] = day_table["seg_activity"] / day_table["avg_activity_20"]

    return day_key, bar_pos, day_table, day_open_full


def indicators(df, open_bars, open_ret_thresh, act_thresh, hold_bars):
    day_key, bar_pos, day_table, day_open_full = _build_day_table(df, open_bars)

    out = pd.DataFrame(index=df.index)
    out["open_ret"] = np.nan
    out["activity_ratio"] = np.nan
    out["seg_low_minus_prevlow"] = np.nan

    entry_mask = bar_pos == (open_bars - 1)
    entry_days = day_key[entry_mask]

    out.loc[entry_mask, "open_ret"] = day_table.reindex(entry_days)["open_ret"].values
    out.loc[entry_mask, "activity_ratio"] = day_table.reindex(entry_days)["activity_ratio"].values
    seg_low_minus_prevlow = (
        day_table.reindex(entry_days)["seg_low"].values
        - day_table.reindex(entry_days)["prev_day_low"].values
    )
    out.loc[entry_mask, "seg_low_minus_prevlow"] = seg_low_minus_prevlow

    # forward-fill solo dentro del mismo dia, hacia adelante (nunca hacia atras)
    out["open_ret"] = out.groupby(day_key)["open_ret"].ffill()
    out["activity_ratio"] = out.groupby(day_key)["activity_ratio"].ffill()
    out["seg_low_minus_prevlow"] = out.groupby(day_key)["seg_low_minus_prevlow"].ffill()

    return out


def generate_signals(df, open_bars, open_ret_thresh, act_thresh, hold_bars):
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    day_key, bar_pos, day_table, day_open_full = _build_day_table(df, open_bars)

    cond1 = day_table["open_ret"] < -open_ret_thresh
    cond2 = day_table["activity_ratio"] < act_thresh
    cond3 = day_table["seg_low"] > day_table["prev_day_low"]
    day_entry_ok = (cond1 & cond2 & cond3).fillna(False)

    if day_entry_ok.sum() == 0:
        return entries, exits

    # posiciones absolutas (iloc) de cada barra, y primera barra / tamano de cada dia
    iloc_pos = np.arange(n)
    day_first_iloc = pd.Series(iloc_pos, index=df.index).groupby(day_key).min()
    bars_in_day = pd.Series(iloc_pos, index=df.index).groupby(day_key).size()

    close_arr = df["close"].values
    day_open_arr = day_open_full.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    valid_days = day_entry_ok.index[day_entry_ok.values]

    for d in valid_days:
        if d not in day_first_iloc.index or d not in bars_in_day.index:
            continue
        first_iloc = int(day_first_iloc.loc[d])
        n_bars = int(bars_in_day.loc[d])

        entry_pos = open_bars - 1
        if entry_pos >= n_bars:
            continue

        entry_iloc = first_iloc + entry_pos
        last_iloc = first_iloc + (n_bars - 1)

        target_hold_iloc = entry_iloc + hold_bars
        window_end = min(target_hold_iloc, last_iloc)

        day_open_val = day_open_arr[entry_iloc]

        exit_iloc = window_end
        if window_end > entry_iloc:
            search_slice = close_arr[entry_iloc + 1: window_end + 1]
            hits = np.where(search_slice >= day_open_val)[0]
            if hits.size > 0:
                exit_iloc = entry_iloc + 1 + hits[0]

        entries_arr[entry_iloc] = True
        exits_arr[exit_iloc] = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits