import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "ret_min": (0.1, 3.0, "float"),
    "hold_bars": (2, 40, "int"),
    "tp_mult": (0.2, 4.0, "float"),
}


def _week_id(index):
    iso = index.isocalendar()
    return iso["year"].astype(int) * 100 + iso["week"].astype(int)


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_n, ret_min, hold_bars, tp_mult):
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    week = _week_id(df.index)
    week_changed = week.ne(week.shift(1))
    week_changed.iloc[0] = True

    # Marca la primera barra completa de cada semana (arranque de semana)
    is_week_start = week_changed

    # Cierre del primer día de la semana actual (referencia de "primer cierre")
    first_close_of_week = close.where(is_week_start).ffill()

    # Último cierre de la barra ANTERIOR al inicio de la semana actual,
    # es decir el último cierre completo de la semana previa.
    last_close_prev_week = close.shift(1).where(is_week_start).ffill()

    # Primer cierre de la semana previa: tomamos el first_close_of_week vigente
    # antes del cambio de semana, desplazado y propagado.
    first_close_prev_week = first_close_of_week.shift(1).where(is_week_start).ffill()

    prev_week_return = (last_close_prev_week - first_close_prev_week) / first_close_prev_week

    atr_pct = atr / close.shift(1)
    atr_pct_at_start = atr_pct.where(is_week_start).ffill()

    threshold = ret_min * atr_pct_at_start

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pct"] = atr_pct
    out["is_week_start"] = is_week_start.astype(float)
    out["prev_week_return"] = prev_week_return
    out["threshold"] = threshold
    out["weak_close_signal"] = ((-prev_week_return) > threshold).astype(float)
    return out


def generate_signals(df, atr_n, ret_min, hold_bars, tp_mult):
    close = df["close"]
    ind = indicators(df, atr_n, ret_min, hold_bars, tp_mult)

    is_week_start = ind["is_week_start"] > 0.5
    weak_close = ind["weak_close_signal"] > 0.5
    atr = ind["atr"]

    entries = (is_week_start & weak_close).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            tp_level = entry_price + tp_mult * entry_atr if not math.isnan(entry_atr) else np.inf
            hit_tp = (not math.isnan(tp_level)) and (close_arr[i] > tp_level)
            hit_time = bars_held >= hold_bars
            if hit_tp or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_price = close_arr[i]
            entry_atr = atr_arr[i]

    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits