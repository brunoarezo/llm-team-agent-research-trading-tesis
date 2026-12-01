import pandas as pd
import numpy as np

PARAM_SPACE = {
    "margen_bps": (0.0, 25.0, "float"),
    "factor_actividad": (0.8, 2.5, "float"),
    "n_dias": (10, 60, "int"),
    "pct_bajo_rango": (5.0, 40.0, "float"),
    "hold_bars": (2, 6, "int"),
}


def _day_key(index):
    return index.normalize()


def _bar_pos(df):
    day = _day_key(df.index)
    return day.groupby(day).cumcount() if False else pd.Series(
        df.groupby(day).cumcount().values, index=df.index
    )


def indicators(df, margen_bps, factor_actividad, n_dias, pct_bajo_rango, hold_bars):
    day = _day_key(df.index)
    bar_pos = pd.Series(df.groupby(day).cumcount().values, index=df.index)

    first_high = df["high"].where(bar_pos == 0)
    first_low = df["low"].where(bar_pos == 0)
    or_high = first_high.groupby(day).transform("first")
    or_low = first_low.groupby(day).transform("first")
    or_range = or_high - or_low

    # media de volumen en la misma posicion horaria de los ultimos n_dias dias
    vol_by_pos = df["volume"].groupby(bar_pos)
    vol_mean_pos = vol_by_pos.transform(
        lambda s: s.shift(1).rolling(n_dias, min_periods=1).mean()
    )

    # percentil bajo del OR_range de los ultimos n_dias dias (un valor por dia)
    or_range_by_day = or_range.groupby(day).first()
    or_range_threshold_by_day = or_range_by_day.shift(1).rolling(
        n_dias, min_periods=1
    ).quantile(pct_bajo_rango / 100.0)
    or_range_threshold = day.map(or_range_threshold_by_day)

    out = pd.DataFrame(index=df.index)
    out["bar_pos"] = bar_pos
    out["or_high"] = or_high
    out["or_low"] = or_low
    out["or_range"] = or_range
    out["vol_mean_pos"] = vol_mean_pos
    out["or_range_threshold"] = or_range_threshold
    out["breakout_level"] = or_high * (1 + margen_bps / 10000.0)
    out["day"] = day
    return out


def generate_signals(df, margen_bps, factor_actividad, n_dias, pct_bajo_rango, hold_bars):
    ind = indicators(df, margen_bps, factor_actividad, n_dias, pct_bajo_rango, hold_bars)

    day = ind["day"]
    bar_pos = ind["bar_pos"]
    is_last_bar_of_day = bar_pos.groupby(day).transform("max") == bar_pos

    cond_breakout = df["close"] > ind["breakout_level"]
    cond_activity = df["volume"] > (factor_actividad * ind["vol_mean_pos"])
    cond_range_ok = ind["or_range"] > ind["or_range_threshold"]
    cond_not_first_bar = bar_pos > 0

    raw_entry = (
        cond_breakout
        & cond_activity
        & cond_range_ok
        & cond_not_first_bar
        & ind["vol_mean_pos"].notna()
        & ind["or_range_threshold"].notna()
    )

    # solo una entrada por dia: la primera barra valida de cada dia
    already_entered_today = raw_entry.groupby(day).cumsum()
    entries = raw_entry & (already_entered_today == 1)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx_positions = np.flatnonzero(entries.values)
    close_vals = df["close"].values
    or_high_vals = ind["or_high"].values
    day_vals = day.values
    is_last_vals = is_last_bar_of_day.values

    for pos in entry_idx_positions:
        d = day_vals[pos]
        exit_pos = None
        for j in range(pos + 1, n):
            if day_vals[j] != d:
                break
            bars_since_entry = j - pos
            invalidated = close_vals[j] < or_high_vals[j]
            time_stop = bars_since_entry >= hold_bars
            last_bar = is_last_vals[j]
            if invalidated or time_stop or last_bar:
                exit_pos = j
                break
        if exit_pos is None:
            # si no hubo salida explicita dentro del dia, forzar en la ultima barra del dia
            same_day_positions = np.flatnonzero(day_vals == d)
            exit_pos = same_day_positions[-1]
        exits.iloc[exit_pos] = True

    return entries, exits