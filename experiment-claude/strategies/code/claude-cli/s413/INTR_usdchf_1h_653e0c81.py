import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "hold_bars": (1, 8, "int"),
    "vent_rango": (4, 36, "int"),
    "stop_bps": (10, 80, "float"),
}


def indicators(df, hora_entrada, hold_bars, vent_rango, stop_bps):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret_prev = close.pct_change()

    bar_range = (high - low)
    rango_vent = bar_range.rolling(vent_rango).mean()
    rango_100 = bar_range.rolling(100).mean()

    hora_idx = pd.Series(df.index.hour, index=df.index)
    dia_semana = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_prev"] = ret_prev
    out["rango_vent"] = rango_vent
    out["rango_100"] = rango_100
    out["hora_idx"] = hora_idx
    out["dia_semana"] = dia_semana
    return out


def generate_signals(df, hora_entrada, hold_bars, vent_rango, stop_bps):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    ind = indicators(df, hora_entrada, hold_bars, vent_rango, stop_bps)

    ret_prev_closed = ind["ret_prev"].shift(1)
    rango_vent_closed = ind["rango_vent"].shift(1)
    rango_100_closed = ind["rango_100"].shift(1)

    es_hora = ind["hora_idx"] == hora_entrada
    es_dia_habil = ind["dia_semana"] <= 4
    retorno_negativo = ret_prev_closed < 0
    calma = rango_vent_closed < (rango_100_closed * 1.0)

    valid = ret_prev_closed.notna() & rango_vent_closed.notna() & rango_100_closed.notna()

    entries = es_hora & es_dia_habil & retorno_negativo & calma & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    stop_frac = stop_bps / 10000.0

    entry_idx_list = np.where(entries.values)[0]
    exit_positions = set()

    for i in entry_idx_list:
        entry_price = open_.iloc[i] if i < n else None
        if entry_price is None or pd.isna(entry_price):
            continue
        stop_price = entry_price * (1.0 - stop_frac)

        target_exit = i + hold_bars
        stop_hit_idx = None

        j_end = min(target_exit, n - 1)
        for j in range(i + 1, j_end + 1):
            if low.iloc[j] <= stop_price:
                stop_hit_idx = j
                break

        if stop_hit_idx is not None:
            exit_positions.add(stop_hit_idx)
        elif target_exit < n:
            exit_positions.add(target_exit)
        else:
            exit_positions.add(n - 1)

    for pos in exit_positions:
        exits.iloc[pos] = True

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits