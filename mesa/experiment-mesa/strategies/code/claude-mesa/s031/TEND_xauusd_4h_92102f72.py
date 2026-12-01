import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "m": (3, 15, "int"),
    "a": (0.5, 3.0, "float"),
    "h": (4, 24, "int"),
    "tgt": (0.5, 3.5, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, m, a, h, tgt):
    tr = _true_range(df)
    trm = tr.rolling(window=20, min_periods=20).mean()

    low = df["low"]
    recent_low = low.rolling(window=m, min_periods=m).min()
    # bloque inmediatamente anterior y disjunto: desplazado m barras hacia atrás
    prev_low = low.shift(m).rolling(window=m, min_periods=m).min()

    threshold = prev_low + a * trm
    margin = recent_low - threshold

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["trm"] = trm
    out["recent_low"] = recent_low
    out["prev_low"] = prev_low
    out["threshold"] = threshold
    out["margin"] = margin
    return out


def generate_signals(df, m, a, h, tgt):
    ind = indicators(df, m, a, h, tgt)
    n = len(df)

    not_midnight = df.index.hour != 0

    condition = ind["margin"] >= 0
    valid_data = ind["recent_low"].notna() & ind["prev_low"].notna() & ind["trm"].notna()

    entries = condition & valid_data & not_midnight

    entries_arr = entries.to_numpy()
    close_arr = df["close"].to_numpy()
    trm_arr = ind["trm"].to_numpy()
    hour_arr = df.index.hour.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    target_price = np.nan

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                entry_idx = i
                entry_price = close_arr[i]
                tr_at_entry = trm_arr[i]
                if np.isnan(tr_at_entry):
                    target_price = np.inf
                else:
                    target_price = entry_price + tgt * tr_at_entry
        else:
            bars_held = i - entry_idx
            hit_target = close_arr[i] >= target_price
            hit_time = bars_held >= h

            if hit_target or hit_time:
                exit_idx = i
                # higiene: si la salida cae en barra de 00:00, ejecutar en la siguiente (04:00)
                if exit_idx < n and hour_arr[exit_idx] == 0 and exit_idx + 1 < n:
                    exit_idx = exit_idx + 1
                if exit_idx < n:
                    exits_arr[exit_idx] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                target_price = np.nan

    exits = pd.Series(exits_arr, index=df.index)

    # no abrir nueva entrada si ya hay posición abierta (se gestiona arriba),
    # pero por higiene del contrato forzamos que entries no coincida con barras
    # donde ya estaba abierta una posición (se resuelve en el motor de backtest
    # vía la secuencia entries/exits ya construida de forma consistente)
    entries = entries & ~exits

    return entries, exits