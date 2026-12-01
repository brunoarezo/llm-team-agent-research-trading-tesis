import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "barra_dia": (0, 11, "int"),
    "atr_n": (5, 30, "int"),
    "sl_atr": (0.5, 4.0, "float"),
    "hold_bars": (1, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, dia_entrada, barra_dia, atr_n, sl_atr, hold_bars):
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    lookback = atr_n * 5
    atr_pct_rank = atr.rolling(lookback, min_periods=lookback).apply(
        lambda x: (x <= x[-1]).sum() / len(x), raw=True
    )

    dow = pd.Series(df.index.dayofweek, index=df.index)
    day_change = dow.ne(dow.shift(1))
    day_id = day_change.cumsum()
    barra_idx = df.groupby(day_id).cumcount()
    barra_idx = pd.Series(barra_idx.values, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pct_rank"] = atr_pct_rank
    out["dow"] = dow
    out["barra_idx"] = barra_idx
    return out


def generate_signals(df, dia_entrada, barra_dia, atr_n, sl_atr, hold_bars):
    ind = indicators(df, dia_entrada, barra_dia, atr_n, sl_atr, hold_bars)

    atr = ind["atr"]
    atr_pct_rank = ind["atr_pct_rank"]
    dow = ind["dow"]
    barra_idx = ind["barra_idx"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    calm = atr_pct_rank.notna() & (atr_pct_rank < 0.9)
    slot_match = (dow == dia_entrada) & (barra_idx == barra_dia)

    candidate = slot_match & calm

    close = df["close"].values
    low = df["low"].values
    atr_vals = atr.values
    cand_idx = np.flatnonzero(candidate.values)

    in_position = False
    position_end_idx = -1

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    cand_set = set(cand_idx.tolist())

    i = 0
    while i < n:
        if not in_position:
            if i in cand_set:
                entries_arr[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr_vals[i]
                entry_i = i
                stop_price = entry_price - sl_atr * entry_atr if not np.isnan(entry_atr) else -np.inf
                position_end_idx = min(i + hold_bars, n - 1)
        else:
            hit_stop = low[i] <= stop_price
            time_exit = i >= position_end_idx
            if hit_stop or time_exit:
                exits_arr[i] = True
                in_position = False
        i += 1

    if in_position:
        exits_arr[n - 1] = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits