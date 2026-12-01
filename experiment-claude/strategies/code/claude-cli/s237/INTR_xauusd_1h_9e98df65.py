import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_barras": (2, 8, "int"),
    "hora_ini": (10, 20, "int"),
    "k_atr": (0.3, 2.5, "float"),
    "k_tp": (0.3, 2.5, "float"),
    "hold_max": (2, 12, "int"),
}


def _atr(df, periodo=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(periodo, min_periods=periodo).mean()


def indicators(df, n_barras, hora_ini, k_atr, k_tp, hold_max):
    atr = _atr(df, 14)

    is_friday = df.index.dayofweek == 4
    hour = df.index.hour
    in_window = is_friday & (hour >= hora_ini)

    # Retorno acumulado de las ultimas n_barras barras cerradas dentro
    # de la ventana [hora_ini, cierre semanal]. Solo usa datos ya cerrados
    # (barra actual incluida como "cerrada" en el momento de decidir).
    window_return = df["close"].pct_change(n_barras)
    window_return = window_return.where(in_window)

    atr_frac = (window_return.abs() * df["close"]) / atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["is_friday"] = is_friday
    out["in_window"] = in_window
    out["window_return"] = window_return
    out["atr_frac"] = atr_frac
    return out


def generate_signals(df, n_barras, hora_ini, k_atr, k_tp, hold_max):
    ind = indicators(df, n_barras, hora_ini, k_atr, k_tp, hold_max)

    entries = (
        ind["in_window"]
        & (ind["window_return"] < 0)
        & (ind["atr_frac"] > k_atr)
    ).fillna(False)

    is_friday = ind["is_friday"]
    hour = df.index.hour
    date = df.index.normalize()

    # Ultima barra viernes disponible por semana (por fecha calendario del viernes)
    friday_dates = date.where(is_friday)
    last_friday_bar = pd.Series(False, index=df.index)
    friday_idx = np.where(is_friday)[0]
    if len(friday_idx) > 0:
        fdates = pd.Series(friday_dates)
        for d in pd.unique(fdates.dropna()):
            mask = fdates == d
            last_pos = np.where(mask.values)[0][-1]
            last_friday_bar.iloc[last_pos] = True

    entries_idx = np.where(entries.values)[0]
    exits = pd.Series(False, index=df.index)
    atr_vals = ind["atr"].values
    close_vals = df["close"].values
    n = len(df)

    for i in entries_idx:
        entry_price = close_vals[i]
        atr_i = atr_vals[i]
        tp_level = entry_price + k_tp * atr_i if not math.isnan(atr_i) else np.inf
        exit_pos = None
        j_end = min(i + hold_max, n - 1)
        for j in range(i + 1, j_end + 1):
            if close_vals[j] >= tp_level:
                exit_pos = j
                break
            if last_friday_bar.iloc[j]:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = j_end
        exits.iloc[exit_pos] = True

    return entries, exits