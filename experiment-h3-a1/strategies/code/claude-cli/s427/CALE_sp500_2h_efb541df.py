import pandas as pd
import numpy as np

PARAM_SPACE = {
    "weekday": (0, 1, "int"),
    "prior_lookback": (3, 12, "int"),
    "prior_thresh": (-0.012, 0.0, "float"),
    "hold_bars": (3, 18, "int"),
}


def indicators(df, weekday, prior_lookback, prior_thresh, hold_bars):
    close = df["close"]

    # Retorno acumulado de las prior_lookback barras previas a la barra actual
    # (usa solo información ya cerrada: close.shift(1) frente a close.shift(1+prior_lookback))
    prior_ret = (close.shift(1) / close.shift(1 + prior_lookback)) - 1.0

    # Máximo de las prior_lookback barras previas a la barra actual (también desplazado)
    prior_max = close.shift(1).rolling(window=prior_lookback, min_periods=prior_lookback).max()

    # Día de la semana de cada barra
    dow = pd.Series(df.index.dayofweek, index=df.index)

    # Marca si la barra es el "arranque de semana" según el parámetro weekday:
    # primera barra cuyo dow == weekday y la barra anterior tiene un dow distinto
    # y mayor o igual (indica cambio de semana) o es la primera barra de la serie.
    is_target_dow = (dow == weekday)
    dow_prev = dow.shift(1)
    is_week_start = is_target_dow & (dow_prev != weekday) & (dow_prev >= weekday)
    # también cubre el caso en que no hay barra con ese dow exacto justo antes
    # (p.ej. el día anterior era fin de semana o festivo): basta con que sea
    # la primera barra del día target tras un día distinto.
    is_week_start = is_week_start | (is_target_dow & dow_prev.isna())

    out = pd.DataFrame(index=df.index)
    out["prior_ret"] = prior_ret
    out["prior_max"] = prior_max
    out["dow"] = dow
    out["is_week_start"] = is_week_start.astype(float)
    return out


def generate_signals(df, weekday, prior_lookback, prior_thresh, hold_bars):
    close = df["close"]
    ind = indicators(df, weekday, prior_lookback, prior_thresh, hold_bars)

    is_week_start = ind["is_week_start"] == 1.0
    prior_ret = ind["prior_ret"]
    prior_max = ind["prior_max"]

    valid = prior_ret.notna() & prior_max.notna()

    entries = is_week_start & valid & (prior_ret < prior_thresh)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.values)[0]
    close_vals = close.values
    prior_max_vals = prior_max.values

    for i in entry_idx:
        target_max = prior_max_vals[i]
        exit_pos = None
        max_j = min(i + hold_bars, n - 1)
        for j in range(i + 1, max_j + 1):
            if not np.isnan(target_max) and close_vals[j] > target_max:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = max_j
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits