import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (11, 15, "int"),
    "hold_bars": (1, 8, "int"),
    "dia_inicio": (1, 3, "int"),
    "dia_fin": (2, 4, "int"),
}


def indicators(df, hora_entrada, hold_bars, dia_inicio, dia_fin):
    out = pd.DataFrame(index=df.index)

    dow = df.index.dayofweek  # lunes=0 ... domingo=6
    hour = df.index.hour

    lo = min(dia_inicio, dia_fin)
    hi = max(dia_inicio, dia_fin)

    out["dow"] = dow
    out["hour"] = hour
    out["en_dia_valido"] = (dow >= lo) & (dow <= hi)
    out["en_hora_entrada"] = hour == hora_entrada

    prev_ret = df["close"].pct_change()
    out["prev_bar_return"] = prev_ret
    out["prev_bar_negativo"] = prev_ret < 0

    return out


def generate_signals(df, hora_entrada, hold_bars, dia_inicio, dia_fin):
    ind = indicators(df, hora_entrada, hold_bars, dia_inicio, dia_fin)

    entries = (
        ind["en_dia_valido"]
        & ind["en_hora_entrada"]
        & ind["prev_bar_negativo"]
    ).fillna(False)

    entry_idx = np.flatnonzero(entries.to_numpy())
    n = len(df)
    exits = pd.Series(False, index=df.index)

    exit_positions = entry_idx + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    return entries, exits