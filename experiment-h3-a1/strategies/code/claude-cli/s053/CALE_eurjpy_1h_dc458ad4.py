import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (10, 20, "int"),
    "n_pre": (3, 24, "int"),
    "vent": (10, 60, "int"),
    "hold": (2, 20, "int"),
}


def indicators(df, hora_entrada, n_pre, vent, hold):
    close = df["close"]

    ret_pre = close.pct_change(n_pre)
    sma = close.rolling(vent).mean()
    dist_sma = close - sma

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_pre"] = ret_pre
    out["sma"] = sma
    out["dist_sma"] = dist_sma
    out["dow"] = dow
    out["hour"] = hour
    return out


def generate_signals(df, hora_entrada, n_pre, vent, hold):
    close = df["close"]
    n = len(df)

    ind = indicators(df, hora_entrada, n_pre, vent, hold)
    dow = ind["dow"]
    hour = ind["hour"]
    ret_pre = ind["ret_pre"]
    dist_sma = ind["dist_sma"]

    is_friday = dow == 4
    is_entry_hour = hour == hora_entrada

    entries = is_friday & is_entry_hour & (ret_pre < 0) & (dist_sma < 0)
    entries = entries.fillna(False)

    # Identificar la última barra disponible de cada viernes (cierre de semana)
    idx_pos = np.arange(n)
    is_friday_arr = is_friday.to_numpy()
    dow_arr = dow.to_numpy()

    last_friday_bar = np.zeros(n, dtype=bool)
    for i in range(n):
        if is_friday_arr[i]:
            is_last = (i == n - 1) or (dow_arr[i + 1] != 4)
            last_friday_bar[i] = is_last

    last_friday_bar = pd.Series(last_friday_bar, index=df.index)

    exits = pd.Series(False, index=df.index)

    entry_positions = np.where(entries.to_numpy())[0]
    last_friday_positions = np.where(last_friday_bar.to_numpy())[0]

    for pos in entry_positions:
        max_hold_pos = pos + hold
        # próximo cierre de semana desde la entrada (inclusive) posterior a pos
        candidatos_cierre = last_friday_positions[last_friday_positions >= pos]
        if len(candidatos_cierre) > 0:
            cierre_semana_pos = candidatos_cierre[0]
        else:
            cierre_semana_pos = n - 1

        exit_pos = min(max_hold_pos, cierre_semana_pos)
        exit_pos = min(exit_pos, n - 1)
        exits.iloc[exit_pos] = True

    return entries, exits