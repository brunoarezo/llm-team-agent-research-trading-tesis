import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "barra_del_dia": (0, 5, "int"),
    "ma_filtro": (10, 100, "int"),
    "hold_bars": (2, 4, "int"),
}


def indicators(df, dia_entrada, barra_del_dia, ma_filtro, hold_bars):
    close = df["close"]
    ma = close.rolling(window=ma_filtro, min_periods=ma_filtro).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    bar_in_day = pd.Series(
        df.groupby(df.index.date).cumcount().values, index=df.index
    )

    out = pd.DataFrame(index=df.index)
    out["ma_filtro"] = ma
    out["close_above_ma"] = (close > ma).astype(float)
    out["dow"] = dow.astype(float)
    out["bar_in_day"] = bar_in_day.astype(float)
    return out


def generate_signals(df, dia_entrada, barra_del_dia, ma_filtro, hold_bars):
    close = df["close"]
    ma = close.rolling(window=ma_filtro, min_periods=ma_filtro).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    bar_in_day = pd.Series(
        df.groupby(df.index.date).cumcount().values, index=df.index
    )

    is_entry_slot = (dow == dia_entrada) & (bar_in_day == barra_del_dia)
    above_ma = close > ma

    entries = (is_entry_slot & above_ma).fillna(False)
    entries = entries.astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())
    exit_positions = entry_positions + hold_bars
    valid = exit_positions < n
    exits.iloc[exit_positions[valid]] = True

    return entries, exits