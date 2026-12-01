import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_er": (10, 48, "int"),
    "thr_er": (0.22, 0.46, "float"),
    "hold_max": (35, 75, "int"),
    "w_exit": (12, 27, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df, n_er, thr_er, hold_max, w_exit):
    tr = _true_range(df)
    tr_sum = tr.rolling(n_er).sum()
    net_move = (df["close"] - df["close"].shift(n_er)).abs()
    er = net_move / tr_sum.replace(0, np.nan)
    er = er.fillna(0.0)

    exit_floor = df["low"].shift(1).rolling(w_exit).min()

    is_midnight = df.index.hour == 0

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["tr_sum"] = tr_sum
    out["net_move"] = net_move
    out["er"] = er
    out["exit_floor"] = exit_floor
    out["is_midnight"] = is_midnight
    return out


def generate_signals(df, n_er, thr_er, hold_max, w_exit):
    ind = indicators(df, n_er, thr_er, hold_max, w_exit)
    er = ind["er"]
    exit_floor = ind["exit_floor"]
    is_midnight = ind["is_midnight"].values

    n = len(df)
    close = df["close"].values
    er_vals = er.values
    exit_floor_vals = exit_floor.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_cond = er_vals >= thr_er

    in_position = False
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if bars_held <= 0:
                # no evaluar salida en la propia barra de entrada
                continue
            cond_time = bars_held >= hold_max
            cond_channel = (not np.isnan(exit_floor_vals[i])) and (close[i] < exit_floor_vals[i])
            cond_exit = cond_time or cond_channel
            if cond_exit:
                if is_midnight[i]:
                    # se pospone a la siguiente barra, no se marca ahora
                    continue
                exits[i] = True
                in_position = False
                entry_idx = -1
        else:
            if np.isnan(er_vals[i]):
                continue
            if not raw_cond[i]:
                continue
            if is_midnight[i]:
                continue
            entries[i] = True
            in_position = True
            entry_idx = i

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s