import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "q_lvl": (0.6, 0.97, "float"),
    "hold_max": (3, 9, "int"),
}

_WIN_MR = 20
_N_HIST = 300
_MIN_RREL = 0.25
_VREL_MIN = 1.15
_EXIT_RANGE_MULT = 1.5


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = np.maximum(df["high"], prev_close) - np.minimum(df["low"], prev_close)
    return tr


def _hourly_median_series(values, hours, window):
    # Para cada barra t, mediana de 'values' en las 'window' barras previas
    # (excluyendo t) que comparten la misma hora que t.
    n = len(values)
    out = np.full(n, np.nan)
    vals_by_hour = {}
    for i in range(n):
        h = hours[i]
        if h not in vals_by_hour:
            vals_by_hour[h] = []
        hist = vals_by_hour[h]
        if len(hist) >= window:
            out[i] = np.median(hist[-window:])
        vals_by_hour[h].append(values[i])
    return out


def indicators(df, q_lvl, hold_max):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    tr = _true_range(df)

    idx = df.index
    if hasattr(idx, "hour"):
        hours = idx.hour.values
    else:
        hours = np.zeros(len(df), dtype=int)

    volume_vals = volume.values.astype(float)
    tr_vals = tr.values.astype(float)

    mv = _hourly_median_series(volume_vals, hours, _WIN_MR)
    mr = _hourly_median_series(tr_vals, hours, _WIN_MR)

    with np.errstate(divide="ignore", invalid="ignore"):
        vrel = volume_vals / mv
        rrel = tr_vals / mr

    denom = np.maximum(rrel, _MIN_RREL)
    with np.errstate(divide="ignore", invalid="ignore"):
        e_abs = vrel / denom

    e_abs_series = pd.Series(e_abs, index=df.index)
    # Cuantil rolling de las 300 barras anteriores, EXCLUYENDO la actual.
    q_e = e_abs_series.shift(1).rolling(window=_N_HIST, min_periods=_N_HIST).quantile(q_lvl)

    operable = pd.Series(hours != 0, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["mv"] = mv
    out["mr"] = mr
    out["vrel"] = vrel
    out["rrel"] = rrel
    out["e_abs"] = e_abs
    out["q_e"] = q_e
    out["operable"] = operable
    out["close_gt_open"] = close > open_
    return out


def generate_signals(df, q_lvl, hold_max):
    ind = indicators(df, q_lvl=q_lvl, hold_max=hold_max)
    n = len(df)

    close = df["close"].values
    open_ = df["open"].values
    hours = ind["operable"].values
    true_range = ind["true_range"].values
    vrel = ind["vrel"].values
    e_abs = ind["e_abs"].values
    q_e = ind["q_e"].values
    operable = ind["operable"].values

    has_history = (
        ~np.isnan(ind["mv"].values)
        & ~np.isnan(ind["mr"].values)
        & ~np.isnan(q_e)
        & ~np.isnan(vrel)
        & ~np.isnan(e_abs)
    )

    cond_entry_raw = (
        (close > open_)
        & (vrel >= _VREL_MIN)
        & (e_abs >= q_e)
        & has_history
        & operable
    )

    # Hora del bróker: usar índice si tiene atributo hour, si no todo cero.
    idx = df.index
    if hasattr(idx, "hour"):
        hour_arr = idx.hour.values
    else:
        hour_arr = np.zeros(n, dtype=int)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1
    bars_held = 0

    # Precalcular mr recalculado por barra (ya está en ind["mr"], que se
    # calcula sobre las 20 barras anteriores de la misma hora, igual criterio
    # que se exige para la condición de salida).
    mr_vals = ind["mr"].values

    for t in range(n):
        if not in_position:
            if cond_entry_raw[t] and operable[t]:
                entries[t] = True
                in_position = True
                entry_bar = t
                bars_held = 0
        else:
            if not operable[t]:
                # No operable: no se puede cerrar aquí, se traslada.
                continue
            bars_held += 1
            cond_time = bars_held >= hold_max
            cond_reversal = (
                (close[t] < open_[t])
                and not np.isnan(mr_vals[t])
                and (true_range[t] > _EXIT_RANGE_MULT * mr_vals[t])
            )
            if cond_time or cond_reversal:
                exits[t] = True
                in_position = False
                entry_bar = -1
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s