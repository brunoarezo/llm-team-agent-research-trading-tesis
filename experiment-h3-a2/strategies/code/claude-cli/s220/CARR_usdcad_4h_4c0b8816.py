import pandas as pd
import numpy as np

PARAM_SPACE = {
    "slow_ma": (20, 100, "int"),
    "slow_mult": (2, 5, "int"),
    "entry_dow": (0, 4, "int"),
    "hold_bars": (10, 60, "int"),
}


def indicators(df, slow_ma, slow_mult, entry_dow, hold_bars):
    close = df["close"]
    fast_struct = close.rolling(slow_ma).mean()
    slow_struct = close.rolling(slow_ma * slow_mult).mean()
    structure_diff = fast_struct - slow_struct

    out = pd.DataFrame(index=df.index)
    out["fast_struct"] = fast_struct
    out["slow_struct"] = slow_struct
    out["structure_diff"] = structure_diff
    out["dow"] = df.index.dayofweek
    return out


def generate_signals(df, slow_ma, slow_mult, entry_dow, hold_bars):
    close = df["close"]
    fast_struct = close.rolling(slow_ma).mean()
    slow_struct = close.rolling(slow_ma * slow_mult).mean()

    structure_up = fast_struct > slow_struct
    above_fast = close > fast_struct

    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_entry_dow = dow == entry_dow
    # primer cierre de la semana con ese día de la semana: no es el mismo dow que la barra anterior
    first_of_week = is_entry_dow & (dow.shift(1) != entry_dow)
    first_of_week = first_of_week.fillna(False)

    entries = structure_up & above_fast & first_of_week
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    below_fast = (close < fast_struct).fillna(False).to_numpy()

    for idx in entry_idx:
        deadline = idx + hold_bars
        exit_pos = None
        # buscar deterioro de estructura antes del plazo
        for j in range(idx + 1, min(deadline, n - 1) + 1):
            if below_fast[j]:
                exit_pos = j
                break
        if exit_pos is None:
            if deadline < n:
                exit_pos = deadline
            else:
                exit_pos = n - 1
        exits.iloc[exit_pos] = True

    return entries, exits