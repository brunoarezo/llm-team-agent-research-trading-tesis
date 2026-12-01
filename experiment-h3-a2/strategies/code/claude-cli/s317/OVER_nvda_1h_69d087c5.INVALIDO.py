import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (3, 12, "int"),
    "hold_bars": (1, 5, "int"),
    "max_bars": (5, 40, "int"),
}


def indicators(df, n_ma, hold_bars, max_bars):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    is_friday = dow == 4

    # última barra de sesión del viernes: el dia cambia en la siguiente barra
    # (o es el último dato de la serie)
    next_date_changes = pd.Series(idx.date, index=idx).shift(-0)
    date_series = pd.Series(idx.date, index=idx)
    next_date = date_series.shift(-1)
    is_last_bar_of_day = (next_date != date_series) | next_date.isna()
    last_friday_bar = is_friday & is_last_bar_of_day

    close = df["close"]
    friday_close = close.where(is_friday)
    # media móvil de los cierres de barras del viernes (solo dentro de la
    # propia sesión de cada viernes, usando datos ya cerrados)
    friday_ma = friday_close.groupby(date_series.where(is_friday)).transform(
        lambda s: s.rolling(n_ma, min_periods=1).mean()
    )

    out = pd.DataFrame(index=idx)
    out["is_last_friday_bar"] = last_friday_bar
    out["friday_ma"] = friday_ma
    out["close_vs_ma"] = close - friday_ma
    return out


def generate_signals(df, n_ma, hold_bars, max_bars):
    ind = indicators(df, n_ma, hold_bars, max_bars)
    idx = df.index
    n = len(idx)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    entry_condition = ind["is_last_friday_bar"] & (ind["close_vs_ma"] < 0)
    entry_positions = np.flatnonzero(entry_condition.to_numpy())

    for pos in entry_positions:
        exit_target = pos + hold_bars
        exit_forced = pos + max_bars
        exit_pos = min(exit_target, exit_forced)
        if exit_pos <= pos:
            exit_pos = pos + 1
        if exit_pos >= n:
            continue
        entries.iloc[pos] = True
        exits.iloc[exit_pos] = True

    return entries, exits