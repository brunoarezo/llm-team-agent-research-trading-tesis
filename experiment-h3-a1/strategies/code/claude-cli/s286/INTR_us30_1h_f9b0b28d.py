import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (13, 20, "int"),
    "umbral_ret": (-0.5, 0.5, "float"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, hora_entrada, umbral_ret, hold_bars):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)
    date = pd.Series(idx.date, index=idx)

    # primer open de cada jornada (dato ya conocido desde el inicio del día)
    first_open = df.groupby(date)["open"].transform("first")

    # retorno de la sesión hasta la barra cerrada actual, sin usar info futura
    session_ret = (df["close"] - first_open) / first_open * 100.0

    out = pd.DataFrame(index=idx)
    out["dow"] = dow
    out["hour"] = hour
    out["session_ret_pct"] = session_ret
    out["is_target_dow"] = dow.isin([1, 2])
    out["is_entry_hour"] = hour == hora_entrada
    out["ret_below_threshold"] = session_ret < umbral_ret
    return out


def generate_signals(df, hora_entrada, umbral_ret, hold_bars):
    ind = indicators(df, hora_entrada, umbral_ret, hold_bars)

    entries = ind["is_target_dow"] & ind["is_entry_hour"] & ind["ret_below_threshold"]
    entries = entries.fillna(False)

    entry_positions = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)

    n = len(df)
    exit_positions = entry_positions + hold_bars
    valid = exit_positions < n
    exit_positions = exit_positions[valid]

    if len(exit_positions) > 0:
        exits.iloc[exit_positions] = True

    return entries, exits