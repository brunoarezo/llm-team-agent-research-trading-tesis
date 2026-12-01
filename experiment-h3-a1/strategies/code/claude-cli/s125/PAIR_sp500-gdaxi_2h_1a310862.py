import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (10, 80, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (2, 20, "int"),
}


def _session_overlap_mask(index):
    # Barras 2h que cubren el solape Fráncfort 14:00-22:00 (cierres 16/18/20/22).
    # Parámetro fijo (no libre), aplicado sobre la hora de la marca temporal del cierre de barra.
    hours = np.asarray(index.hour)
    mask = np.isin(hours, [16, 18, 20, 22])
    return pd.Series(mask, index=index)


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # df_a = sp500, df_b = gdaxi (orden declarado en "Instrumentos: sp500, gdaxi")
    r_sp = np.log(close_a / close_a.shift(lookback))
    r_dax = np.log(close_b / close_b.shift(lookback))
    d = r_dax - r_sp

    d_mean = d.rolling(lookback).mean()
    d_std = d.rolling(lookback).std()
    z = (d - d_mean) / d_std

    in_overlap = _session_overlap_mask(df_a.index)

    out = pd.DataFrame(index=df_a.index)
    out["r_sp"] = r_sp
    out["r_dax"] = r_dax
    out["d"] = d
    out["d_mean"] = d_mean
    out["d_std"] = d_std
    out["z"] = z
    out["in_overlap"] = in_overlap.astype(bool)
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max)

    idx = df_a.index
    n = len(idx)

    z_vals = ind["z"].to_numpy()
    overlap_vals = ind["in_overlap"].to_numpy()

    # Última barra de solape de cada día -> cierre forzoso (no arrastrar gap de apertura).
    day_keys = idx.normalize().to_numpy()
    last_overlap_pos = {}
    for i in range(n):
        if overlap_vals[i]:
            last_overlap_pos[day_keys[i]] = i
    is_session_last = [False] * n
    for pos in last_overlap_pos.values():
        is_session_last[pos] = True

    # Se construyen listas planas de Python (siempre escribibles) y al final se
    # envuelven en Series nuevas, evitando escribir sobre vistas/arrays de pandas
    # que puedan quedar marcados como solo lectura.
    entries_long = [False] * n
    exits_long = [False] * n
    entries_short = [False] * n
    exits_short = [False] * n

    state = 0  # 0 = flat, 1 = largo el spread (compra sp500 / vende gdaxi), -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        if not overlap_vals[i]:
            continue
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if state == 0:
            if zi >= z_entry:
                entries_long[i] = True
                state = 1
                bars_in_pos = 0
            elif zi <= -z_entry:
                entries_short[i] = True
                state = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            force_exit = is_session_last[i] or (bars_in_pos >= hold_max)
            exit_cond = (abs(zi) <= z_exit) or force_exit
            if state == 1 and exit_cond:
                exits_long[i] = True
                state = 0
                bars_in_pos = 0
            elif state == -1 and exit_cond:
                exits_short[i] = True
                state = 0
                bars_in_pos = 0

    entries_long_s = pd.Series(entries_long, index=idx, dtype=bool)
    exits_long_s = pd.Series(exits_long, index=idx, dtype=bool)
    entries_short_s = pd.Series(entries_short, index=idx, dtype=bool)
    exits_short_s = pd.Series(exits_short, index=idx, dtype=bool)

    return entries_long_s, exits_long_s, entries_short_s, exits_short_s