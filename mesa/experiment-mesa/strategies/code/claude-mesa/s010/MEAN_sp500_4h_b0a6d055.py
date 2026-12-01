import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 50, "int"),
    "hold_max": (5, 30, "int"),
}

_OP_HOURS = [4, 8, 12, 16, 20]


def _causal_rmax(df, n):
    """Rolling max de rango (high-low) sobre las n barras OPERABLES previas,
    excluyendo la barra actual y excluyendo la barra de 00:00 de la serie."""
    hours = df.index.hour
    operable_mask = np.isin(hours, _OP_HOURS)
    rng = (df["high"] - df["low"]).values
    op_range_full = np.where(operable_mask, rng, np.nan)

    op_positions = np.where(operable_mask)[0]
    op_vals = op_range_full[op_positions]
    op_series = pd.Series(op_vals)
    rmax_op = op_series.rolling(window=n, min_periods=n).max().shift(1).values

    rmax_full = np.full(len(df), np.nan)
    rmax_full[op_positions] = rmax_op
    return operable_mask, op_range_full, rmax_full


def indicators(df, n, hold_max):
    operable_mask, op_range_full, rmax_full = _causal_rmax(df, n)

    op_range = pd.Series(op_range_full, index=df.index)
    rmax = pd.Series(rmax_full, index=df.index)
    ratio = op_range / rmax
    bearish = (df["close"] < df["open"])

    valid = operable_mask & rmax.notna().values & (rmax.values > 0)
    signal_raw = valid & (ratio.values >= 1.05) & bearish.values

    out = pd.DataFrame(
        {
            "operable": operable_mask.astype(float),
            "range": (df["high"] - df["low"]).values,
            "op_range": op_range.values,
            "Rmax": rmax.values,
            "ratio": ratio.values,
            "bearish": bearish.astype(float).values,
            "signal_raw": signal_raw.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, hold_max):
    hours = df.index.hour
    operable_mask = np.isin(hours, _OP_HOURS)
    _, op_range_full, rmax_full = _causal_rmax(df, n)

    n_bars = len(df)
    open_ = df["open"].values
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values

    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    in_position = False
    pending_entry = None  # dict: {"S": ..., "low_t": ...}
    pending_exit = False
    target = None
    invalidation = None
    bars_since_entry = 0

    for i in range(n_bars):
        is_op = bool(operable_mask[i])

        # 1) Ejecutar entrada pendiente (fijada en una barra anterior)
        if pending_entry is not None and is_op and not in_position:
            S = pending_entry["S"]
            low_t = pending_entry["low_t"]
            entry_open = open_[i]
            cand_target = entry_open + 0.50 * S
            cand_invalid = low_t - 0.50 * S
            if entry_open >= cand_target or entry_open <= cand_invalid:
                # clausula de cancelacion
                pending_entry = None
            else:
                entries[i] = True
                in_position = True
                target = cand_target
                invalidation = cand_invalid
                bars_since_entry = 0
                pending_exit = False
                pending_entry = None
        elif pending_entry is not None and in_position:
            # senal con posicion abierta: se descarta
            pending_entry = None

        # 2) Ejecutar salida pendiente (fijada en una barra anterior)
        if pending_exit and is_op and in_position:
            exits[i] = True
            in_position = False
            pending_exit = False
            target = None
            invalidation = None
            bars_since_entry = 0

        # 3) Evaluar condiciones de salida con los datos de ESTA barra
        #    (incluida la de 00:00), salvo en la propia barra de entrada
        if in_position and not entries[i]:
            bars_since_entry += 1
            if not pending_exit:
                if close[i] >= target:
                    pending_exit = True
                elif close[i] <= invalidation:
                    pending_exit = True
                elif bars_since_entry >= hold_max:
                    pending_exit = True

        # 4) Detectar nueva senal (solo barra operable, sin posicion, sin
        #    entrada pendiente)
        if is_op and not in_position and pending_entry is None:
            r = op_range_full[i]
            rm = rmax_full[i]
            if not np.isnan(r) and not np.isnan(rm) and rm > 0:
                if r >= 1.05 * rm and close[i] < open_[i]:
                    pending_entry = {"S": r, "low_t": low[i]}

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s